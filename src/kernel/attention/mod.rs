//! Shared attention, rotary embeddings, and KV buffer operations.

mod dispatch;
#[cfg(feature = "cuda")]
mod long_prefill;
mod ops;
pub(crate) mod partitioned;
mod reference;
#[cfg(feature = "vulkan")]
pub(crate) mod vulkan;

use dispatch::RotaryFactors;
pub(crate) use dispatch::qsa_indexed;
pub use dispatch::{
    attention as gqa, attention_batched as gqa_batched, cache_resize, cache_write, graph_attention,
    graph_cache_write, graph_rope, refresh_inputs, rope, topk,
};
pub(crate) use dispatch::{
    attention_prefill, draft_attention, flash_enabled, graph_rotate_and_cache, sigmoid_topk,
    supports_gqa, turnsense_causal,
};
pub(crate) use reference::{
    RotaryTable, apply_partial_rotary, attention_mask, partial_angles, partial_rotary,
};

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
        (seq >= MIN_TOKENS && base > 0.0)
            .then(|| RotaryFactors::get(&mut self.factors, device, seq, dim, position, base))
    }
}

#[cfg(all(test, feature = "kernel-bench"))]
// Dispatch runs on a separate backend worker. Only isolated GPU tests
// override this during capture, never production or normal benchmark builds.
pub(crate) static MERGE_MODE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(4);
