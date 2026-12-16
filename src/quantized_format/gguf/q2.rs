use super::bytes::byte;
use super::bytes::read_f16_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::{QuantDecode, QuantFormat};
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
impl QuantDecode for Q2_0 {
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
impl QuantDecode for Q2_K {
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

impl QuantFormat for Q2_0 {
    const BLOCK_LAYOUT: (usize, usize) = (64, 18);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<64, 18>(values, output)?;
        use super::encode::{max_abs, ratio, store_half};
        let scale = store_half(output, 0, max_abs(values))?;
        output[2..].fill(0);
        for (lane, &value) in values.iter().enumerate() {
            let code = (ratio(value, scale).round().clamp(-1.0, 1.0) + 1.0) as u8;
            output[2 + lane / 4] |= code << (2 * (lane % 4));
        }
        Ok(())
    }
}

impl QuantFormat for Q2_K {
    const BLOCK_LAYOUT: (usize, usize) = (256, 84);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<256, 84>(values, output)?;
        use half::f16;
        fn code(value: f32, step: f32, offset: f32) -> u8 {
            if step > 0.0 {
                ((value - offset) * step.recip()).round().clamp(0.0, 3.0) as u8
            } else {
                0
            }
        }

        let mut steps = [0.0f32; 16];
        let mut offsets = [0.0f32; 16];
        for (group, values) in values.chunks_exact(16).enumerate() {
            let lo = values.iter().copied().fold(0.0, f32::min);
            let hi = values.iter().copied().fold(lo, f32::max);
            let step = (hi - lo) / 3.0;
            let (mut sum_x, mut sum_q, mut sum_qq, mut sum_qx) = (0.0, 0.0, 0.0, 0.0);
            for &value in values {
                let q = f32::from(code(value, step, lo));
                sum_x += value;
                sum_q += q;
                sum_qq += q * q;
                sum_qx += q * value;
            }
            let determinant = 16.0 * sum_qq - sum_q * sum_q;
            let (step, offset) = if determinant > 0.0 {
                let step = ((16.0 * sum_qx - sum_q * sum_x) / determinant).max(0.0);
                let offset = (sum_x - step * sum_q) / 16.0;
                if offset > 0.0 {
                    ((sum_qx / sum_qq).max(0.0), 0.0)
                } else {
                    (step, offset)
                }
            } else {
                (step, lo)
            };
            steps[group] = step;
            offsets[group] = -offset;
        }

        let super_scale =
            |values: &[f32; 16]| f16::from_f32(values.iter().copied().fold(0.0, f32::max) / 15.0);
        let d = super_scale(&steps);
        let dmin = super_scale(&offsets);
        let nibble = |value: f32, scale: f16| {
            if scale.to_f32() > 0.0 {
                (value / scale.to_f32()).round().clamp(0.0, 15.0) as u8
            } else {
                0
            }
        };
        let block = output;
        block.fill(0);
        anyhow::ensure!(
            d.is_finite() && dmin.is_finite(),
            "unrepresentable Q2_K scale"
        );
        block[80..82].copy_from_slice(&d.to_le_bytes());
        block[82..84].copy_from_slice(&dmin.to_le_bytes());
        for (group, values) in values.chunks_exact(16).enumerate() {
            let scale = nibble(steps[group], d);
            let min = nibble(offsets[group], dmin);
            block[group] = scale | (min << 4);
            let step = d.to_f32() * f32::from(scale);
            let offset = -dmin.to_f32() * f32::from(min);
            for (i, &value) in values.iter().enumerate() {
                let lane = group * 16 + i;
                let byte = 16 + (lane / 128) * 32 + lane % 32;
                block[byte] |= code(value, step, offset) << (2 * ((lane % 128) / 32));
            }
        }
        Ok(())
    }
}
