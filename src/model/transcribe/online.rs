//! Session-local LoRA state. Cloning a snapshot shares the frozen GPU buffers.
use super::encoder::Block;
use anyhow::{Context, Result};
use burn::tensor::{Device, Gradients, Tensor, TensorData};

const RANK: usize = 8;
/// Set encoder_rate to zero to adapt just the vocabulary projection.
#[derive(Clone, Copy)]
pub struct AdapterConfig {
    pub encoder_rate: f32,
    pub head_rate: f32,
    /// Weight of KL(frozen || online) summed over frames per target token.
    pub frozen_kl: f32,
}
impl Default for AdapterConfig {
    fn default() -> Self {
        Self {
            encoder_rate: 0.002,
            head_rate: 0.04,
            frozen_kl: 0.,
        }
    }
}
#[derive(Clone)]
pub struct Adapter {
    pub(super) config: AdapterConfig,
    pub(super) blocks: Vec<Block>,
    pub(super) head: Rank,
    pub(super) steps: usize,
    pub(super) pending: Option<(usize, Rank)>,
}
#[derive(serde::Serialize)]
pub struct Update {
    pub(super) step: usize,
    pub(super) applied: usize,
    pub(super) loss: f32,
    pub(super) penalty: f32,
    pub(super) rows: usize,
    pub(super) ms: f64,
    pub(super) active_blocks: usize,
}

#[derive(Clone)]
pub(super) struct Rank {
    a: Tensor<2>,
    b: Tensor<2>,
}
impl Rank {
    pub fn new(input: usize, output: usize, device: &Device, seed: &mut u32) -> Self {
        // Seeded, zero-output initialization makes the first draft reproducible.
        let data = (0..input * RANK)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (*seed as f32 / u32::MAX as f32 - 0.5) * (12. / input as f32).sqrt()
            })
            .collect::<Vec<_>>();
        Self {
            a: Tensor::from_data(TensorData::new(data, [input, RANK]), device),
            b: Tensor::zeros([RANK, output], device),
        }
    }
    pub fn apply(&self, x: Tensor<2>) -> Tensor<2> {
        x.matmul(self.a.clone()).matmul(self.b.clone())
    }
    pub fn tracked(&self) -> Self {
        Self {
            a: self.a.clone().autodiff().require_grad(),
            b: self.b.clone().autodiff().require_grad(),
        }
    }
    fn gradient(tracked: &Self, grads: &mut Gradients) -> Result<Self> {
        Ok(Self {
            a: tracked
                .a
                .grad_remove(grads)
                .context("missing LoRA A gradient")?,
            b: tracked
                .b
                .grad_remove(grads)
                .context("missing LoRA B gradient")?,
        })
    }
    pub fn update(
        &mut self,
        tracked: &Self,
        grads: &mut Gradients,
        rate: f32,
    ) -> Result<Tensor<1>> {
        self.apply_gradient(Self::gradient(tracked, grads)?, rate)
    }
    fn apply_gradient(&mut self, grad: Self, rate: f32) -> Result<Tensor<1>> {
        let mut energy = Tensor::zeros([1], &self.a.device());
        for (weight, g) in [(&mut self.a, grad.a), (&mut self.b, grad.b)] {
            energy = energy + g.clone().square().sum();
            // Bounded online SGD, no optimizer state or retained graph.
            *weight = (weight.clone() - g.clamp(-1., 1.) * rate).clamp(-0.25, 0.25);
        }
        Ok(energy)
    }
}

impl Adapter {
    // Accumulate detached per-utterance gradients, not clipped parameter deltas.
    // The head is immutable until the current batch is complete.
    pub(super) fn accumulate(
        &mut self,
        tracked: &Rank,
        grads: &mut Gradients,
        size: usize,
        flush: bool,
    ) -> Result<(usize, Tensor<1>)> {
        let mut sum = Rank::gradient(tracked, grads)?;
        let mut count = 1;
        if let Some((n, prev)) = self.pending.take() {
            count += n;
            sum.a = sum.a + prev.a;
            sum.b = sum.b + prev.b;
        }
        if count < size && !flush {
            let energy = sum.a.clone().square().sum() + sum.b.clone().square().sum();
            self.pending = Some((count, sum));
            return Ok((0, energy));
        }
        if count > 1 {
            sum.a = sum.a / count as f32;
            sum.b = sum.b / count as f32;
        }
        Ok((count, self.head.apply_gradient(sum, self.config.head_rate)?))
    }
}
