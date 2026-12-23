//! Qwen model implementations and chat protocol.

pub(super) mod chat;
pub mod flash_next;
pub use flash_next::qwen4;
pub mod qwen2;
pub mod qwen3;
pub mod qwen35;
