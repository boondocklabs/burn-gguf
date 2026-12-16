use super::bytes::byte;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `F8_E4M3` layout.
pub struct F8_E4M3;

impl GgufFormat for F8_E4M3 {
    const GGML_TYPE: GGMLType = GGMLType::F8_E4M3;
}

#[cube]
pub(super) fn e4m3_magnitude(bits: usize) -> f32 {
    let exponent = (bits >> 3) & 15;
    let mantissa = bits & 7;
    if exponent == 0 {
        f32::cast_from(mantissa) * 0.001953125f32
    } else {
        f32::reinterpret(u32::cast_from(((exponent + 120) << 23) | (mantissa << 20)))
    }
}

#[cube]
impl QuantDecode for F8_E4M3 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let bits = byte(raw, index);
        let magnitude = e4m3_magnitude(bits & 127);
        let value = select(bits & 128 == 0, magnitude, -magnitude);
        T::cast_from(select(
            bits & 127 == 127,
            f32::reinterpret(0x7fc00000u32),
            value,
        ))
    }
}

impl QuantFormat for F8_E4M3 {
    const BLOCK_LAYOUT: (usize, usize) = (1, 1);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<1, 1>(values, output)?;
        output[0] = super::encode::e4m3_code(values[0]);
        Ok(())
    }
}
