//! Shared LoRA factors used by packed decoder models.

use crate::packed::PackedWeight;
use anyhow::{Context, Result};
use burn::{
    module::Module,
    tensor::{Device, Shape, Tensor},
};

#[derive(Module, Debug)]
pub(crate) struct Lora {
    pub(crate) a: PackedWeight,
    pub(crate) b: PackedWeight,
}
impl Lora {
    pub(crate) fn new(
        input: usize,
        output: usize,
        rank: usize,
        seed: &mut u64,
        device: &Device,
    ) -> Result<Self> {
        let elements = |width: usize| {
            width
                .checked_mul(rank)
                .and_then(|n| n.checked_mul(4))
                .filter(|&n| n <= u32::MAX as usize)
                .context("LoRA factor exceeds packed kernel limits")
        };
        let a_bytes = elements(input)?;
        let b_bytes = elements(output)?;
        let bound = (3. / input as f32).sqrt();
        let a: Vec<f32> = (0..a_bytes / 4)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((*seed >> 32) as u32 as f64 / u32::MAX as f64) as f32 * 2. - 1.) * bound
            })
            .collect();
        let bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(Self {
            a: PackedWeight::from_gguf(&bytes, Shape::new([rank, input]), 0, device)?
                .require_grad(),
            b: PackedWeight::from_gguf(&vec![0; b_bytes], Shape::new([output, rank]), 0, device)?
                .require_grad(),
        })
    }
    pub(crate) fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [batch, seq, input] = x.dims();
        self.b
            .matmul(self.a.matmul(x.reshape([batch * seq, input]), 0), 0)
            .reshape([batch, seq, self.b.shape()[1]])
    }
}
