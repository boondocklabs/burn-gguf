use super::{GGMLType, GgufFormat};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `I8` layout.
pub struct I8;

impl GgufFormat for I8 {
    const GGML_TYPE: GGMLType = GGMLType::I8;
}

#[cube]
impl QuantFormat for I8 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        T::cast_from(f32::cast_from(i8::reinterpret(raw[index])))
    }
}
