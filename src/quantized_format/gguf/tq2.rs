use super::bytes::byte;
use super::bytes::read_f16_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `TQ2_0` layout.
pub struct TQ2_0;

impl GgufFormat for TQ2_0 {
    const GGML_TYPE: GGMLType = GGMLType::TQ2_0;
}

#[cube]
impl QuantFormat for TQ2_0 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 256 * 66;
        let lane = index % 256;
        let offset = lane / 128 * 32 + lane % 32;
        let shift = 2 * ((lane % 128) / 32);
        let code = (byte(raw, block + offset) >> shift) & 3;
        T::cast_from((f32::cast_from(code) - 1.0f32) * read_f16_le(raw, block + 64))
    }
}
