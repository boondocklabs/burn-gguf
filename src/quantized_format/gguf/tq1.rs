use super::bytes::byte;
use super::bytes::read_f16_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `TQ1_0` layout.
pub struct TQ1_0;

impl GgufFormat for TQ1_0 {
    const GGML_TYPE: GGMLType = GGMLType::TQ1_0;
}

#[cube]
impl QuantFormat for TQ1_0 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 256 * 54;
        let lane = index % 256;
        let mut offset = lane % 32;
        let mut trit = lane / 32;
        if lane >= 240 {
            offset = 48 + (lane - 240) % 4;
            trit = (lane - 240) / 4;
        } else if lane >= 160 {
            offset = 32 + (lane - 160) % 16;
            trit = (lane - 160) / 16;
        }
        let power = if trit == 0 {
            1usize
        } else if trit == 1 {
            3usize
        } else if trit == 2 {
            9usize
        } else if trit == 3 {
            27usize
        } else {
            81usize
        };
        let code = (((byte(raw, block + offset) * power) & 255) * 3) >> 8;
        T::cast_from((f32::cast_from(code) - 1.0f32) * read_f16_le(raw, block + 52))
    }
}
