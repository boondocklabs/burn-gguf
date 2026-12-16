use super::{GGMLType, GgufFormat, bytes::read_f16_le};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `F16` layout.
pub struct F16;

impl GgufFormat for F16 {
    const GGML_TYPE: GGMLType = GGMLType::F16;
}

#[cube]
impl QuantFormat for F16 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        T::cast_from(read_f16_le(raw, index * 2))
    }
}
