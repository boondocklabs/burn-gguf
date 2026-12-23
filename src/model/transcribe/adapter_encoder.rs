use super::super::{Adapter, online::Rank};
use super::*;
use anyhow::{Context, ensure};
use burn::tensor::{Device, TensorData};

impl Encoder {
    pub(in crate::model::transcribe) fn dual_prefix(&self) -> bool {
        self.draft_layers.is_some()
    }
    pub(in crate::model::transcribe) fn adapter(&self, device: &Device) -> Result<Adapter> {
        let mut blocks = self
            .draft_layers
            .clone()
            .context("online LoRA needs a dual encoder")?;
        ensure!(blocks.len() == 12, "expected 12 tuned blocks");
        let mut seed = 17;
        for block in &mut blocks {
            for (i, p) in block.targets().into_iter().enumerate() {
                *p.rank() = Some(Rank::new(
                    if i < 4 { 768 } else { 2304 },
                    768,
                    device,
                    &mut seed,
                ));
            }
        }
        Ok(Adapter {
            config: Default::default(),
            blocks,
            head: Rank::new(768, 16384, device, &mut seed),
            steps: 0,
            pending: None,
        })
    }
}
impl Block {
    fn targets(&mut self) -> [&mut Linear; 6] {
        let [q, k, v, o] = self.attention.projections();
        [
            q,
            k,
            v,
            o,
            self.first.1.down_mut(),
            self.second.1.down_mut(),
        ]
    }
    fn tracked(&self) -> Self {
        let mut block = self.clone();
        for (norm, ff) in [&mut block.first, &mut block.second] {
            norm.track();
            ff.track()
        }
        block.att_norm.track();
        block.attention.track();
        block.conv_norm.track();
        block.input.track();
        block.output.track();
        block.kernel = block.kernel.autodiff();
        block.bias = block.bias.autodiff();
        block.scale = block.scale.autodiff();
        block.shift = block.shift.autodiff();
        block
    }
}
impl Adapter {
    // Replay one checkpoint at a time. The attention mask reproduces the
    // rolling chunk cache, while the convolution is left padded and causal.
    pub(in crate::model::transcribe) async fn backward(
        &mut self,
        tape: &[Vec<Tensor<2>>],
        mut grad: Tensor<2>,
        chunk: usize,
        history: usize,
    ) -> Result<usize> {
        let rows = grad.dims()[0];
        let device = grad.device().autodiff();
        let tables = rope_tables(0, rows, 96, 10000., &device);
        let values = super::super::adapter_policy::mask(rows, chunk, history);
        let mask = Tensor::from_data(TensorData::new(values, [1, rows, rows]), &device);
        let mut active = 0;
        for (base, inputs) in self.blocks.iter_mut().zip(tape).rev() {
            let mut block = base.tracked();
            let x = Tensor::cat(inputs.clone(), 0).autodiff().require_grad();
            let norm = block.first.0.apply(x.clone());
            let mut h = History {
                rows: 0,
                kv: None,
                conv: None,
                mask: Some(mask.clone()),
            };
            let (y, _) = block.apply(
                x.clone(),
                norm,
                &tables,
                false,
                &block.first.0,
                Some(&mut h),
            );
            let mut grads = (y * grad.autodiff()).sum().backward();
            grad = x
                .grad_remove(&mut grads)
                .context("missing block input gradient")?;
            let mut energies = vec![];
            for (p, t) in base.targets().into_iter().zip(block.targets()) {
                energies.push(p.rank().as_mut().unwrap().update(
                    t.rank().as_ref().unwrap(),
                    &mut grads,
                    self.config.encoder_rate,
                )?);
            }
            // Fence each temporary dense block before unpacking the next.
            let energy = Tensor::cat(energies, 0)
                .sum()
                .into_data_async()
                .await?
                .try_into_vec_as::<f32>()?[0];
            ensure!(energy.is_finite(), "nonfinite encoder gradients");
            active += usize::from(energy > 0.);
        }
        Ok(active)
    }
}
