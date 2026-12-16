use super::bytes::read_u32_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `I32` layout.
pub struct I32;

impl GgufFormat for I32 {
    const GGML_TYPE: GGMLType = GGMLType::I32;
}

#[cube]
impl QuantFormat for I32 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        T::cast_from(f32::cast_from(i32::reinterpret(read_u32_le(
            raw,
            index * 4,
        ))))
    }
}
