use super::bytes::byte;
use super::bytes::read_f16_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `Q2_0` layout.
pub struct Q2_0;

impl GgufFormat for Q2_0 {
    const GGML_TYPE: GGMLType = GGMLType::Q2_0;
}

/// Type marker for the GGUF `Q2_K` layout.
pub struct Q2_K;

impl GgufFormat for Q2_K {
    const GGML_TYPE: GGMLType = GGMLType::Q2_K;
}

#[cube]
impl QuantFormat for Q2_0 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 64 * 18;
        let lane = index % 64;
        let code = (byte(raw, block + 2 + lane / 4) >> (2 * (lane % 4))) & 3;
        T::cast_from((f32::cast_from(code) - 1.0f32) * read_f16_le(raw, block))
    }
}

#[cube]
impl QuantFormat for Q2_K {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 256 * 84;
        let lane = index % 256;
        let offset = lane / 128 * 32 + lane % 32;
        let shift = 2 * ((lane % 128) / 32);
        let metadata = byte(raw, block + lane / 16);
        let code = (byte(raw, block + 16 + offset) >> shift) & 3;
        let scale = read_f16_le(raw, block + 80) * f32::cast_from(metadata & 15);
        let min = read_f16_le(raw, block + 82) * f32::cast_from(metadata >> 4);
        T::cast_from(scale * f32::cast_from(code) - min)
    }
}
