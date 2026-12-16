use super::bytes::nibble;
use super::bytes::{byte, read_f16_le, read_u16_le};
use super::{GGMLType, GgufFormat};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `IQ4_NL` layout.
pub struct IQ4_NL;

impl GgufFormat for IQ4_NL {
    const GGML_TYPE: GGMLType = GGMLType::IQ4_NL;
}

/// Type marker for the GGUF `IQ4_XS` layout.
pub struct IQ4_XS;

impl GgufFormat for IQ4_XS {
    const GGML_TYPE: GGMLType = GGMLType::IQ4_XS;
}

#[cube]
pub(crate) fn iq4_value(code: u32) -> f32 {
    // Four packed signed bytes per word: branchless lookup instead of sixteen
    // divergent control-flow paths for the nonlinear IQ4 levels.
    let lo = select(code < 4, 0xbfad9881u32, 0xf6eaddcfu32);
    let hi = select(code < 12, 0x26190d01u32, 0x71594535u32);
    let word = select(code < 8, lo, hi);
    f32::cast_from(i8::reinterpret(u8::cast_from(
        (word >> ((code % 4) * 8)) & 255,
    )))
}

#[cube]
impl QuantFormat for IQ4_NL {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 32 * 18;
        let code = nibble(raw, block + 2, index % 32, 16);
        T::cast_from(read_f16_le(raw, block) * iq4_value(u32::cast_from(code)))
    }
}

#[cube]
impl QuantFormat for IQ4_XS {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 256 * 136;
        let group = (index % 256) / 32;
        let lane = index % 32;
        let low = (byte(raw, block + 4 + group / 2) >> (4 * (group % 2))) & 15;
        let high = (usize::cast_from(read_u16_le(raw, block + 2)) >> (2 * group)) & 3;
        let scale = f32::cast_from(low | (high << 4)) - 32.0f32;
        let code = nibble(raw, block + 8 + 16 * group, lane, 16);
        T::cast_from((read_f16_le(raw, block) * scale) * iq4_value(u32::cast_from(code)))
    }
}
