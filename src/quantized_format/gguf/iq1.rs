use super::bytes::{byte, read_f16_le, read_u16_le};
use super::tables::lookup_byte;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;
use half::f16;

/// Type marker for the GGUF `IQ1_S` layout.
pub struct IQ1_S;

impl GgufFormat for IQ1_S {
    const GGML_TYPE: GGMLType = GGMLType::IQ1_S;
}

/// Type marker for the GGUF `IQ1_M` layout.
pub struct IQ1_M;

impl GgufFormat for IQ1_M {
    const GGML_TYPE: GGMLType = GGMLType::IQ1_M;
}

#[cube]
impl QuantDecode for IQ1_S {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let tables = tables.unwrap();
        let block = index / 256 * 50;
        let lane = index % 256;
        let group = lane / 32;
        let octet = lane % 32 / 8;
        let high = usize::cast_from(read_u16_le(raw, block + 34 + 2 * group));
        let code = byte(raw, block + 2 + lane / 8) | (((high >> (3 * octet)) & 7) << 8);
        let delta = select(high & 0x8000 == 0, 0.125f32, -0.125f32);
        let value = i8::reinterpret(u8::cast_from(lookup_byte(tables, 2 * code, lane % 8)));
        let scale = read_f16_le(raw, block) * f32::cast_from(2 * ((high >> 12) & 7) + 1);
        T::cast_from(scale * (f32::cast_from(value) + delta))
    }
}

#[cube]
impl QuantDecode for IQ1_M {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let tables = tables.unwrap();
        let block = index / 256 * 56;
        let group = (index % 256) / 32;
        let octet = (index % 32) / 8;
        let lane = index % 8;
        let sc0 = u32::cast_from(read_u16_le(raw, block + 48));
        let sc1 = u32::cast_from(read_u16_le(raw, block + 50));
        let sc2 = u32::cast_from(read_u16_le(raw, block + 52));
        let sc3 = u32::cast_from(read_u16_le(raw, block + 54));
        let bits = (sc0 >> 12) | ((sc1 >> 8) & 0xf0) | ((sc2 >> 4) & 0xf00) | (sc3 & 0xf000);
        let base = f32::cast_from(f16::reinterpret(u16::cast_from(bits)));
        let scale = (u32::cast_from(read_u16_le(raw, block + 48 + 2 * (group / 2)))
            >> u32::cast_from(6 * (group % 2) + 3 * (octet / 2)))
            & 7;
        let high = byte(raw, block + 32 + 2 * group + octet / 2) >> (4 * (octet % 2));
        let code = byte(raw, block + 4 * group + octet) | ((high & 7) << 8);
        let value = i8::reinterpret(u8::cast_from(lookup_byte(tables, 2 * code, lane)));
        let delta = select(high & 8 == 0, 0.125f32, -0.125f32);
        T::cast_from((base * f32::cast_from(2 * scale + 1)) * (f32::cast_from(value) + delta))
    }
}

impl QuantFormat for IQ1_S {
    const BLOCK_LAYOUT: (usize, usize) = (256, 50);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<256, 50>(values, output)?;
        use super::encode::{iq1_grid, max_abs, odd_base, odd_code, store_half};
        let scales: [f32; 8] =
            std::array::from_fn(|group| max_abs(&values[group * 32..(group + 1) * 32]) / 1.125);
        let base = store_half(output, 0, odd_base(&scales, 7, 1.0))?;
        for (group, values) in values.chunks_exact(32).enumerate() {
            let code = odd_code(scales[group], base, 7, 1.0);
            let scale = base * f32::from(2 * code + 1);
            let candidate = |delta| {
                let matches: [(f32, usize); 4] = std::array::from_fn(|octet| {
                    iq1_grid(&values[octet * 8..(octet + 1) * 8], scale, delta)
                });
                (matches.iter().map(|r| r.0).sum::<f32>(), matches)
            };
            let positive = candidate(0.125);
            let negative = candidate(-0.125);
            let use_negative = negative.0 < positive.0;
            let codes = if use_negative { negative.1 } else { positive.1 };
            let mut high = (u16::from(use_negative) << 15) | (u16::from(code) << 12);
            for (octet, (_, index)) in codes.into_iter().enumerate() {
                output[2 + 4 * group + octet] = index as u8;
                high |= ((index >> 8) as u16) << (3 * octet);
            }
            output[34 + 2 * group..36 + 2 * group].copy_from_slice(&high.to_le_bytes());
        }
        Ok(())
    }
}

impl QuantFormat for IQ1_M {
    const BLOCK_LAYOUT: (usize, usize) = (256, 56);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<256, 56>(values, output)?;
        use super::encode::{iq1_grid, max_abs, odd_base, odd_code};
        let scales: [f32; 16] =
            std::array::from_fn(|group| max_abs(&values[group * 16..(group + 1) * 16]) / 1.125);
        let base = half::f16::from_f32(odd_base(&scales, 7, 1.0));
        anyhow::ensure!(base.is_finite(), "unrepresentable IQ1_M scale");
        let mut metadata =
            std::array::from_fn::<_, 4, _>(|i| ((base.to_bits() >> (4 * i)) & 15) << 12);
        output.fill(0);
        for (group, values) in values.chunks_exact(16).enumerate() {
            let code = odd_code(scales[group], base.to_f32(), 7, 1.0);
            let scale = base.to_f32() * f32::from(2 * code + 1);
            metadata[group / 4] |= u16::from(code) << (3 * (group % 4));
            for (octet, values) in values.chunks_exact(8).enumerate() {
                let positive = iq1_grid(values, scale, 0.125);
                let negative = iq1_grid(values, scale, -0.125);
                let use_negative = negative.0 < positive.0;
                let index = if use_negative { negative.1 } else { positive.1 };
                output[2 * group + octet] = index as u8;
                let high = (index >> 8) as u8 | (u8::from(use_negative) << 3);
                output[32 + group] |= high << (4 * octet);
            }
        }
        for (bytes, word) in output[48..].chunks_exact_mut(2).zip(metadata) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }
}
