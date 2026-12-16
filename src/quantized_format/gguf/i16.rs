use super::bytes::read_u16_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `I16` layout.
pub struct I16;

impl GgufFormat for I16 {
    const GGML_TYPE: GGMLType = GGMLType::I16;
}

#[cube]
impl QuantFormat for I16 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        T::cast_from(f32::cast_from(i16::reinterpret(read_u16_le(
            raw,
            index * 2,
        ))))
    }
}
