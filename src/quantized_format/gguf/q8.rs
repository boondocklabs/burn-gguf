use super::bytes::read_u32_le;
use super::{GGMLType, GgufFormat, bytes::read_f16_le};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `Q8_0` layout.
pub struct Q8_0;

impl GgufFormat for Q8_0 {
    const GGML_TYPE: GGMLType = GGMLType::Q8_0;
}

#[cube]
impl QuantDecode for Q8_0 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 32 * 34;
        let code = f32::cast_from(i8::reinterpret(raw[block + 2 + index % 32]));
        T::cast_from(read_f16_le(raw, block) * code)
    }
}

/// Type marker for the GGUF `Q8_1` layout.
pub struct Q8_1;

impl GgufFormat for Q8_1 {
    const GGML_TYPE: GGMLType = GGMLType::Q8_1;
}

/// Type marker for the GGUF `Q8_K` layout.
pub struct Q8_K;

impl GgufFormat for Q8_K {
    const GGML_TYPE: GGMLType = GGMLType::Q8_K;
}

#[cube]
impl QuantDecode for Q8_1 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 32 * 36;
        let code = f32::cast_from(i8::reinterpret(raw[block + 4 + index % 32]));
        T::cast_from(read_f16_le(raw, block) * code)
    }
}

#[cube]
impl QuantDecode for Q8_K {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 256 * 292;
        let scale = f32::reinterpret(read_u32_le(raw, block));
        let code = f32::cast_from(i8::reinterpret(raw[block + 4 + index % 256]));
        T::cast_from(scale * code)
    }
}

impl QuantFormat for Q8_0 {
    const BLOCK_LAYOUT: (usize, usize) = (32, 34);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<32, 34>(values, output)?;
        use super::encode::{max_abs, store_half};
        let scale = store_half(output, 0, max_abs(values) / 127.0)?;
        encode_q8_codes(values, &mut output[2..], scale);
        Ok(())
    }
}

impl QuantFormat for Q8_1 {
    const BLOCK_LAYOUT: (usize, usize) = (32, 36);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<32, 36>(values, output)?;
        use super::encode::{max_abs, store_half};
        let scale = store_half(output, 0, max_abs(values) / 127.0)?;
        encode_q8_codes(values, &mut output[4..], scale);
        let sum: i32 = output[4..]
            .iter()
            .map(|&value| i32::from(value as i8))
            .sum();
        store_half(output, 2, scale * sum as f32)?;
        Ok(())
    }
}

impl QuantFormat for Q8_K {
    const BLOCK_LAYOUT: (usize, usize) = (256, 292);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<256, 292>(values, output)?;
        let scale = super::encode::max_abs(values) / 127.0;
        output[..4].copy_from_slice(&scale.to_le_bytes());
        encode_q8_codes(values, &mut output[4..260], scale);
        for group in 0..16 {
            let sum: i16 = output[4 + group * 16..4 + (group + 1) * 16]
                .iter()
                .map(|&value| i16::from(value as i8))
                .sum();
            output[260 + 2 * group..262 + 2 * group].copy_from_slice(&sum.to_le_bytes());
        }
        Ok(())
    }
}

fn encode_q8_codes(values: &[f32], output: &mut [u8], scale: f32) {
    output.fill(0);
    if scale > 0.0 {
        let inverse = scale.recip();
        for (&value, code) in values.iter().zip(output) {
            *code = (value * inverse).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}
