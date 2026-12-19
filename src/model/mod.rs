mod adapter_checkpoint;
pub mod chat_template;
pub mod cohere;
pub mod decoder;
mod dense;
pub mod inference;
pub mod llama;
pub mod qwen;
pub mod strategy;
pub mod training;
#[cfg(feature = "speech")]
pub mod transcribe;
pub mod turnsense;
mod turnsense_kernels;

pub use cohere::{attention, attention_shard, decode};
pub use qwen::{qwen2, qwen3, qwen35};

/// Common model metadata available without a tokenizer or a decoding cache.
pub trait Model {
    fn model_info(&self) -> ModelInfo;
}

#[derive(Clone, Copy, Debug)]
pub struct ModelInfo {
    pub architecture: &'static str,
    pub context: usize,
    pub vocab: usize,
}

/// Internal dispatches exposed only to the checkpoint-free Criterion suite.
#[cfg(feature = "kernel-bench")]
#[doc(hidden)]
pub mod kernel_bench {
    use burn::tensor::Device;
    pub fn supports_partitioned(device: &Device) -> bool {
        crate::kernel::capabilities::client(device)
            .as_ref()
            .is_some_and(crate::kernel::attention::partitioned::supported)
    }
    pub fn supports_gqa(device: &Device, dim: usize) -> bool {
        crate::kernel::attention::supports_gqa(device, dim)
    }
    pub fn supports_recurrence(device: &Device, dim: usize) -> bool {
        crate::kernel::capabilities::row_plane(device).is_some_and(|p| dim.is_multiple_of(p))
    }
    pub use super::qwen::qwen35::kernel::{conv, delta, rope as qwen_rope};
    pub use crate::kernel::attention::partitioned::decode_attention;
    pub use crate::kernel::attention::{
        cache_resize, cache_write, gqa as attention, gqa_batched as attention_batched,
        graph_attention, graph_cache_write, graph_rope, refresh_inputs, rope, topk,
    };
}
