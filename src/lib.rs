#![doc = include_str!("../README.md")]

pub mod error;
#[cfg(not(target_arch = "wasm32"))]
pub mod kernel;
pub mod loader;
pub mod model;
#[cfg(not(target_arch = "wasm32"))]
pub mod packed;
#[cfg(not(target_arch = "wasm32"))]
pub mod quantized_format;
#[cfg(feature = "sampling")]
pub mod sampling;
#[cfg(not(target_arch = "wasm32"))]
mod target;
#[cfg(feature = "vulkan")]
pub mod vulkan;

pub use error::EngineError;
pub use loader::GgufLoader;
pub use model::Model;
#[cfg(not(target_arch = "wasm32"))]
pub use model::decoder::DecoderModel;
#[cfg(not(target_arch = "wasm32"))]
pub use model::inference::{
    ChatMessage, ChatOutput, GenerationOptions, LoadOptions, ModelCapabilities, ModelInfo,
    PrefillPrecision, TextModel, TextSession, ThinkingProtocol, load_text_model,
    load_text_model_with_prefill,
};
#[cfg(not(target_arch = "wasm32"))]
pub use model::strategy::{
    RewardVerifier, Rlvr, StepLoss, Supervised, TrainingSample, TrainingStrategy,
};
#[cfg(not(target_arch = "wasm32"))]
pub use model::training::{
    LoraConfig, LoraGradients, LoraStep, LoraTrainable, causal_lm_loss, load_lora_model,
};
#[cfg(not(target_arch = "wasm32"))]
pub use packed::PackedWeight;

// Consumers must use the same Burn types/backend as the native operators.
pub use burn;
