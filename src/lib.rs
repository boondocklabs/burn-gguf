#![doc = include_str!("../README.md")]

pub mod error;
pub mod kernel;
pub mod loader;
#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
pub mod metal_upload;
pub mod model;
pub mod packed;
pub mod quantize;
pub mod quantized_format;
#[cfg(feature = "sampling")]
pub mod sampling;
mod target;
#[cfg(feature = "vulkan")]
pub mod vulkan;

pub use error::EngineError;
pub use loader::GgufLoader;
pub use model::inference::{
    ChatMessage, ChatOutput, GenerationOptions, LoadOptions, ModelCapabilities, ModelInfo,
    PrefillPrecision, TextModel, TextSession, ThinkingProtocol, load_text_model,
    load_text_model_with_prefill,
};
pub use model::strategy::{
    RewardVerifier, Rlvr, StepLoss, Supervised, TrainingSample, TrainingStrategy,
};
pub use model::training::{
    LoraConfig, LoraGradients, LoraStep, LoraTrainable, causal_lm_loss, load_lora_model,
};
pub use model::{Model, decoder::DecoderModel};
pub use packed::PackedWeight;

// Consumers must use the same Burn types/backend as the native operators.
pub use burn;
