use super::{GGMLType, GgufFormat, bytes::read_u16_le};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `BF16` layout.
pub struct BF16;

impl GgufFormat for BF16 {
    const GGML_TYPE: GGMLType = GGMLType::BF16;
}

#[cube]
impl QuantFormat for BF16 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let bits = u32::cast_from(read_u16_le(raw, index * 2)) << 16;
        T::cast_from(f32::reinterpret(bits))
    }
}
