use super::super::{Adapter, AdapterConfig, Update, adapter_policy::feasible};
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
        self.configured_adapter(AdapterConfig::default())
    }

    pub fn configured_adapter(&self, config: AdapterConfig) -> Result<Adapter> {
        ensure!(
            config.head_rate > 0.
                && [config.head_rate, config.encoder_rate, config.frozen_kl]
                    .iter()
                    .all(|x| x.is_finite() && *x >= 0.),
            "invalid adaptation config"
        );
        ensure!(
            self.supports_online(),
            "online adaptation requires a timed dual WebGPU model"
        );
        let mut a = self.encoder.adapter(&self.device)?;
        a.config = config;
        if config.encoder_rate == 0. {
            a.blocks.clear();
        }
        Ok(a)
    }
}
impl<M: std::ops::Deref<Target = TranscribeNano>> Stream<M> {
    /// Share the frozen encoder output between head-only streams at the same chunk.
    pub async fn push_frozen_chunk(&mut self, base: &Self) -> Result<Draft> {
        ensure!(
            self.encoder
                .adapter
                .as_ref()
                .is_some_and(|a| a.config.encoder_rate == 0.)
                && base.encoder.adapter.is_none()
                && std::ptr::eq(&*self.model, &*base.model)
                && self.chunk_samples == base.chunk_samples
                && self.hidden.len() + 1 == base.hidden.len()
                && self.frames < base.frames,
            "mismatched frozen stream"
        );
        self.frames = base.frames;
        // Only further frozen chunks may be appended. There is no private encoder cache.
        self.finished = true;
        self.project_chunk(base.hidden.last().unwrap().clone())
            .await
    }
    /// Reuse a correction only for the same audio prefix and exact candidate IDs.
    pub fn use_correction(&mut self, proposal: &[u32], verified: &[u32]) -> Result<()> {
        ensure!(self.proposal.ids() == proposal, "different candidates");
        self.proposal.replace(&self.ids, verified);
        Ok(())
    }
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
        self.adapt_with_reference(targets, samples, None).await
    }

    pub async fn adapt_with_reference(
        &self,
        targets: &[u32],
        samples: usize,
        frozen: Option<&Self>,
    ) -> Result<Option<(Adapter, Update)>> {
        self.adapt_batch(targets, samples, frozen, 1, false).await
    }
    /// Pass the returned snapshot into the next utterance even when the
    /// optimizer deferred the step. Flush a partial batch at the end of a run.
    pub async fn adapt_batch(
        &self,
        targets: &[u32],
        samples: usize,
        frozen: Option<&Self>,
        size: usize,
        flush: bool,
    ) -> Result<Option<(Adapter, Update)>> {
        let start = web_time::Instant::now();
        let Some(mut adapter) = self.encoder.adapter.clone() else {
            return Ok(None);
        };
        ensure!(
            size > 0 && (size == 1 || adapter.config.encoder_rate == 0.),
            "minibatches require a head-only adapter"
        );
        let rows = self.frames.div_ceil(8);
        if samples.abs_diff(rows * 1280) > self.chunk_samples * 3 {
            return Ok(None);
        }
        let n = targets.len();
        if !feasible(rows, targets) {
            return Ok(None);
        }
        let h = self.model.draft.as_ref().unwrap();
        let hidden = Tensor::cat(self.hidden.clone(), 0).autodiff();
        let train_encoder = adapter.config.encoder_rate > 0.;
        let hidden = if train_encoder {
            hidden.require_grad()
        } else {
            hidden
        };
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
        let logp = activation::log_softmax(logits, 1);
        let loss = module::ctc_loss(
            logp.clone().reshape([rows, 1, 16384]),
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
        let (objective, penalty) = if adapter.config.frozen_kl > 0. {
            let base = frozen.context("regularization needs the frozen stream")?;
            ensure!(
                base.encoder.adapter.is_none()
                    && base.frames == self.frames
                    && base.chunk_samples == self.chunk_samples
                    && std::ptr::eq(&*base.model, &*self.model),
                "expected the matching frozen draft"
            );
            let z = (Tensor::cat(base.hidden.clone(), 0) - h.mean.clone()) / h.std.clone();
            let z = if h.config.int8 { round_int8(z) } else { z };
            let logq = activation::log_softmax(z.matmul(h.weight.clone()) + h.bias.clone(), 1);
            let kl = (logq.clone().exp().autodiff() * (logq.autodiff() - logp)).sum()
                * (adapter.config.frozen_kl / n as f32);
            let scalar = kl
                .clone()
                .inner()
                .into_data_async()
                .await?
                .try_into_vec_as::<f32>()?[0];
            ensure!(scalar.is_finite(), "nonfinite KL");
            (loss + kl, scalar)
        } else {
            (loss, 0.)
        };
        let mut grads = objective.backward();
        let (applied, energy) = adapter.accumulate(&rank, &mut grads, size, flush)?;
        let energy = energy.into_data_async().await?.try_into_vec_as::<f32>()?[0];
        ensure!(energy.is_finite() && energy > 0., "invalid CTC gradients");
        let chunk = self.chunk_samples / 1280;
        let active_blocks = if train_encoder {
            let grad = hidden
                .grad_remove(&mut grads)
                .context("missing CTC gradient")?;
            let active_blocks = adapter
                .backward(
                    &self.encoder.tape,
                    grad,
                    chunk,
                    chunk * (h.config.attention_chunks - 1),
                )
                .await?;
            ensure!(active_blocks == 12, "incomplete LoRA gradient chain");
            active_blocks
        } else {
            0
        };
        adapter.steps += usize::from(applied > 0);
        let update = Update {
            step: adapter.steps,
            applied,
            loss: value,
            penalty,
            rows,
            ms: start.elapsed().as_secs_f64() * 1000.,
            active_blocks,
        };
        Ok(Some((adapter, update)))
    }
}
