use super::bytes::byte;
use super::bytes::read_f16_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `Q3_K` layout.
pub struct Q3_K;

impl GgufFormat for Q3_K {
    const GGML_TYPE: GGMLType = GGMLType::Q3_K;
}

#[cube]
impl QuantFormat for Q3_K {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 256 * 110;
        let lane = index % 256;
        let group = lane / 16;
        let offset = lane / 128 * 32 + lane % 32;
        let shift = 2 * ((lane % 128) / 32);
        let code = (byte(raw, block + 32 + offset) >> shift) & 3;
        let high = (byte(raw, block + lane % 32) >> (lane / 32)) & 1;
        let lo = (byte(raw, block + 96 + group % 8) >> (4 * (group / 8))) & 15;
        let hi = (byte(raw, block + 104 + group % 4) >> (2 * (group / 4))) & 3;
        let scale = f32::cast_from(lo | (hi << 4)) - 32.0f32;
        let value = f32::cast_from(code) - 4.0f32 * f32::cast_from(high ^ 1);
        T::cast_from((read_f16_le(raw, block + 108) * scale) * value)
    }
}
