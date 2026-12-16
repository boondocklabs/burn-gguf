use super::bytes::{read_u32_le, rounded_right};
use super::{GGMLType, GgufFormat};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `I64` layout.
pub struct I64;

impl GgufFormat for I64 {
    const GGML_TYPE: GGMLType = GGMLType::I64;
}

#[cube]
impl QuantFormat for I64 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let lo = read_u32_le(raw, index * 8);
        let hi = read_u32_le(raw, index * 8 + 4);
        let sign = hi & 0x80000000;
        let negative = sign != 0;
        let lo_mag = if negative { 0u32 - lo } else { lo };
        let hi_mag = if negative {
            !hi + select(lo == 0, 1u32, 0u32)
        } else {
            hi
        };
        let bits = if hi_mag == 0 {
            u32::reinterpret(f32::cast_from(lo_mag))
        } else {
            let mut top = 0u32;
            let mut v = hi_mag;
            while v > 1 {
                v >>= 1;
                top += 1;
            }
            let q = rounded_right(lo_mag, hi_mag, top + 9);
            ((top + 158) << 23) + q
        };
        T::cast_from(f32::reinterpret(sign | bits))
    }
}
