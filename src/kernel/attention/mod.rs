//! Shared attention, rotary embeddings, and KV buffer operations.

mod dispatch;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) mod metal;
mod ops;
mod reference;
#[cfg(feature = "vulkan")]
pub(crate) mod vulkan;

use dispatch::RotaryFactors;
#[cfg(feature = "cuda")]
pub(crate) use dispatch::qsa_indexed;
pub use dispatch::{
    attention as gqa, attention_batched as gqa_batched, cache_resize, cache_write, graph_attention,
    graph_cache_write, graph_rope, refresh_inputs, rope, topk,
};
pub(crate) use dispatch::{
    attention_prefill, cuda_flash_enabled, graph_rotate_and_cache, turnsense_causal,
};
pub(crate) use reference::{RotaryTable, attention_mask, partial_rotary};

/// Rotary coefficients shared by layers processing one input span.
#[derive(Default)]
pub(crate) struct RotaryCache {
    pub(crate) reference: Option<RotaryTable>,
    factors: Option<RotaryFactors>,
}

impl RotaryCache {
    pub(crate) fn prefill_factors(
        &mut self,
        device: &burn::tensor::Device,
        seq: usize,
        dim: usize,
        position: usize,
        base: f64,
    ) -> Option<&RotaryFactors> {
        const MIN_TOKENS: usize = 64;
        (seq >= MIN_TOKENS
            && base > 0.0
            && crate::target::Target::of(device) == crate::target::Target::Cuda)
            .then(|| RotaryFactors::get(&mut self.factors, device, seq, dim, position, base))
    }
}
