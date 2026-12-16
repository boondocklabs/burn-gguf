use super::bytes::{read_u32_le, rounded_right};
use super::{GGMLType, GgufFormat};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `F64` layout.
pub struct F64;

impl GgufFormat for F64 {
    const GGML_TYPE: GGMLType = GGMLType::F64;
}

#[cube]
impl QuantDecode for F64 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let lo = read_u32_le(raw, index * 8);
        let hi = read_u32_le(raw, index * 8 + 4);
        let sign = hi & 0x80000000;
        let exp = (hi >> 20) & 0x7ff;
        let fraction_hi = hi & 0xfffff;
        let mut bits = 0u32;
        if exp == 0x7ff {
            bits = if (fraction_hi | lo) == 0 {
                0x7f800000u32
            } else {
                0x7fc00000u32
            };
        } else if exp > 1150 {
            bits = 0x7f800000u32;
        } else if exp >= 897 {
            bits = ((exp - 897) << 23) + rounded_right(lo, fraction_hi | 0x100000, 29);
        } else if exp >= 873 {
            bits = rounded_right(lo, fraction_hi | 0x100000, 926 - exp);
        }
        T::cast_from(f32::reinterpret(sign | bits))
    }
}

impl QuantFormat for F64 {
    const BLOCK_LAYOUT: (usize, usize) = (1, 8);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<1, 8>(values, output)?;
        *output = (values[0] as f64).to_le_bytes();
        Ok(())
    }
}
