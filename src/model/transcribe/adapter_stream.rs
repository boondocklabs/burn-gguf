use super::super::{Adapter, Update, adapter_policy::feasible};
use super::*;
use burn::tensor::{Int, activation, module};
impl TranscribeNano {
    pub fn supports_online(&self) -> bool {
        self.draft_block() == Some(12)
            && self.encoder.dual_prefix()
            && self.alignment.is_some()
            && matches!(
                self.device.as_dispatch(),
                burn::backend::DispatchDevice::Cube(_)
            )
    }
    pub fn new_adapter(&self) -> Result<Adapter> {
        ensure!(
            self.supports_online(),
            "online adaptation requires a timed dual WebGPU model"
        );
        self.encoder.adapter(&self.device)
    }
}
impl<M: std::ops::Deref<Target = TranscribeNano>> Stream<M> {
    pub fn raw_ids(&self) -> &[u32] {
        &self.ids
    }
    pub fn attach_adapter(&mut self, adapter: &Adapter) -> Result<()> {
        ensure!(
            self.frames == 0 && self.block == 12,
            "attach at the start of a draft"
        );
        self.encoder.adapter = Some(adapter.clone());
        self.encoder.tape = vec![vec![]; self.block];
        Ok(())
    }
    /// Use the original decoder's token IDs, never provisional CTC emissions.
    /// Only publish the new snapshot after the full backward sweep succeeds.
    pub async fn adapt(
        &self,
        targets: &[u32],
        samples: usize,
    ) -> Result<Option<(Adapter, Update)>> {
        let start = web_time::Instant::now();
        let Some(mut adapter) = self.encoder.adapter.clone() else {
            return Ok(None);
        };
        let rows = self.frames.div_ceil(8);
        if samples.abs_diff(rows * 1280) > self.chunk_samples * 3 {
            return Ok(None);
        }
        let n = targets.len();
        if !feasible(rows, targets) {
            return Ok(None);
        }
        let h = self.model.draft.as_ref().unwrap();
        let hidden = Tensor::cat(self.hidden.clone(), 0)
            .autodiff()
            .require_grad();
        let x = (hidden.clone() - h.mean.clone().autodiff()) / h.std.clone().autodiff();
        let x = if h.config.int8 {
            round_int8(x.clone().inner()).autodiff() + (x.clone() - x.detach())
        } else {
            x
        };
        let rank = adapter.head.tracked();
        let logits = x.clone().matmul(h.weight.clone().autodiff())
            + h.bias.clone().autodiff()
            + rank.apply(x);
        let dev = hidden.device();
        let labels = Tensor::<2, Int>::from_data(
            TensorData::new(
                targets.iter().map(|&v| v as i32).collect::<Vec<_>>(),
                [1, n],
            ),
            &dev,
        );
        let len =
            |v: usize| Tensor::<1, Int>::from_data(TensorData::new(vec![v as i32], [1]), &dev);
        let loss = module::ctc_loss(
            activation::log_softmax(logits, 1).reshape([rows, 1, 16384]),
            labels,
            len(rows),
            len(n),
            0,
        ) / n as f32;
        let value = loss
            .clone()
            .inner()
            .into_data_async()
            .await?
            .try_into_vec_as::<f32>()?[0];
        ensure!(value.is_finite(), "nonfinite CTC loss");
        let mut grads = loss.backward();
        let grad = hidden
            .grad_remove(&mut grads)
            .context("missing CTC gradient")?;
        let energy = adapter
            .head
            .update(&rank, &mut grads, 0.04)?
            .into_data_async()
            .await?
            .try_into_vec_as::<f32>()?[0];
        ensure!(energy.is_finite() && energy > 0., "invalid CTC gradients");
        let chunk = self.chunk_samples / 1280;
        let active_blocks = adapter
            .backward(
                &self.encoder.tape,
                grad,
                chunk,
                chunk * (h.config.attention_chunks - 1),
            )
            .await?;
        ensure!(active_blocks == 12, "incomplete LoRA gradient chain");
        adapter.steps += 1;
        let update = Update {
            step: adapter.steps,
            loss: value,
            rows,
            ms: start.elapsed().as_secs_f64() * 1000.,
            active_blocks,
        };
        Ok(Some((adapter, update)))
    }
}
