use gguf_rs::GGMLType;

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("Tensor conversion error")]
    TensorConversion,

    #[error("Tensor {0} not found")]
    TensorNotFound(String),

    #[error("Unknown GGML type {0}")]
    UnknownGgmlType(u32),

    #[error("Unsupported GGML type {0}")]
    UnsupportedGgmlType(GGMLType),

    #[error("Tensor too large {0}")]
    TensorTooLarge(String),

    #[error("out of bounds {0}")]
    TensorOutOfBounds(String),

    #[error("Invalid tensor shape {0}")]
    InvalidTensorShape(String),

    #[error("Invalid tensor bytes. Expected {expected} got {actual}")]
    InvalidTensorBytes { expected: usize, actual: usize },
}
