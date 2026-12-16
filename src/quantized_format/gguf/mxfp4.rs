use super::bytes::{byte, nibble};
use super::{GGMLType, GgufFormat};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `MXFP4` layout.
pub struct MXFP4;

impl GgufFormat for MXFP4 {
    const GGML_TYPE: GGMLType = GGMLType::MXFP4;
}

#[cube]
fn e2m1_magnitude_units(code: usize) -> usize {
    let code = code & 7;
    if code < 4 {
        code
    } else {
        (2usize + (code & 1)) << (code / 2 - 1)
    }
}

#[cube]
pub(super) fn e2m1_units(code: usize) -> f32 {
    let magnitude = e2m1_magnitude_units(code);
    let value = f32::cast_from(magnitude);
    select(code & 8 == 0 || magnitude == 0, value, -value)
}

#[cube]
impl QuantDecode for MXFP4 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 32 * 17;
        let exponent = byte(raw, block);
        let code = nibble(raw, block + 1, index % 32, 16);
        let value = if exponent < 2 {
            // Construct subnormal results directly to avoid flushing the scale.
            let units = e2m1_magnitude_units(code) << exponent;
            let bits = if units < 8 {
                units << 21
            } else if units < 16 {
                0x01000000usize | ((units - 8) << 20)
            } else {
                0x01800000usize | ((units - 16) << 19)
            };
            let sign = select(units != 0 && code & 8 != 0, 0x80000000usize, 0usize);
            f32::reinterpret(u32::cast_from(bits | sign))
        } else {
            f32::reinterpret(u32::cast_from((exponent - 1) << 23)) * e2m1_units(code)
        };
        T::cast_from(value)
    }
}

impl QuantFormat for MXFP4 {
    const BLOCK_LAYOUT: (usize, usize) = (32, 17);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<32, 17>(values, output)?;
        use super::encode::{max_abs, pack_e2m1};
        let peak = max_abs(values);
        let exponent = if peak == 0.0 {
            0
        } else {
            ((f64::from(peak) / 12.0).log2().ceil() as i32 + 128).clamp(0, 254)
        };
        output[0] = exponent as u8;
        pack_e2m1(values, &mut output[1..], 2.0f64.powi(exponent - 128) as f32);
        Ok(())
    }
}
