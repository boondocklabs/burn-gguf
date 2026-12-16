use super::bytes::byte;
use super::bytes::read_f16_le;
use super::tables::{IQ3S, IQ3XXS};
use super::{GGMLType, GgufFormat};
use super::{
    bytes::read_u32_le,
    tables::{lookup_byte, sign_pattern, signed_grid_value, signed_grid4},
};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `IQ3_XXS` layout.
pub struct IQ3_XXS;

impl GgufFormat for IQ3_XXS {
    const GGML_TYPE: GGMLType = GGMLType::IQ3_XXS;
}

/// Type marker for the GGUF `IQ3_S` layout.
pub struct IQ3_S;

impl GgufFormat for IQ3_S {
    const GGML_TYPE: GGMLType = GGMLType::IQ3_S;
}

#[cube]
impl QuantDecode for IQ3_XXS {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let (word, signs, scale) = xxs_grid(raw, tables.unwrap(), index);
        T::cast_from(signed_grid_value(word, signs, scale, index % 4))
    }
}

#[cube]
fn xxs_grid(raw: &Tensor<u8>, tables: &Tensor<u32>, index: usize) -> (u32, u32, f32) {
    let block = index / 256 * 98;
    let in_block = index % 256;
    let group = in_block / 32;
    let octet = in_block % 32 / 8;
    let half = in_block % 8 / 4;
    let bits = read_u32_le(raw, block + 66 + 4 * group);
    let signs = sign_pattern(bits >> u32::cast_from(7 * octet)) >> u32::cast_from(4 * half);
    let scale = (read_f16_le(raw, block) * (0.5f32 + f32::cast_from(bits >> 28))) * 0.5f32;
    let code = byte(raw, block + 2 + in_block / 4);
    (tables[comptime!(IQ3XXS) + code], signs, scale)
}

#[cube]
pub(super) fn decode_xxs_quartet<T: Float>(
    raw: &Tensor<u8>,
    tables: &Tensor<u32>,
    index: usize,
) -> Vector<T, Const<4>> {
    let (word, signs, scale) = xxs_grid(raw, tables, index);
    signed_grid4::<T>(word, signs, scale)
}

#[cube]
impl QuantDecode for IQ3_S {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let tables = tables.unwrap();
        let block = index / 256 * 110;
        let lane = index % 256;
        let group = lane / 32;
        let high = (byte(raw, block + 66 + group) >> (lane % 32 / 4)) & 1;
        let code = byte(raw, block + 2 + lane / 4) | (high << 8);
        let scale = (byte(raw, block + 106 + group / 2) >> (4 * (group % 2))) & 15;
        let signs = byte(raw, block + 74 + lane / 8);
        let factor = read_f16_le(raw, block) * f32::cast_from(1 + 2 * scale);
        let value = factor * f32::cast_from(lookup_byte(tables, comptime!(IQ3S) + code, lane % 4));
        T::cast_from(select((signs >> (lane % 8)) & 1 == 0, value, -value))
    }
}

impl QuantFormat for IQ3_XXS {
    const BLOCK_LAYOUT: (usize, usize) = (256, 98);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<256, 98>(values, output)?;
        use super::encode::{max_abs, odd_base, odd_code, signed_grid, store_half};
        use crate::loader::iq_tables::IQ3XXS_GRID;
        let scales: [f32; 8] =
            std::array::from_fn(|group| max_abs(&values[group * 32..(group + 1) * 32]) / 62.0);
        let base = store_half(output, 0, odd_base(&scales, 15, 0.25))?;
        for (group, values) in values.chunks_exact(32).enumerate() {
            let code = odd_code(scales[group], base, 15, 0.25);
            let scale = base * f32::from(2 * code + 1) * 0.25;
            let mut metadata = u32::from(code) << 28;
            for (octet, values) in values.chunks_exact(8).enumerate() {
                let (first, lo) =
                    signed_grid(&values[..4], &IQ3XXS_GRID, u32::to_le_bytes, scale, false);
                let (second, hi) =
                    signed_grid(&values[4..], &IQ3XXS_GRID, u32::to_le_bytes, scale, false);
                let mut signs = lo | (hi << 4);
                if signs.count_ones() % 2 != 0 {
                    let lane = values
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                        .unwrap()
                        .0;
                    signs ^= 1 << lane;
                }
                let offset = 2 + group * 8 + octet * 2;
                output[offset] = first as u8;
                output[offset + 1] = second as u8;
                metadata |= u32::from(signs & 127) << (7 * octet);
            }
            output[66 + group * 4..70 + group * 4].copy_from_slice(&metadata.to_le_bytes());
        }
        Ok(())
    }
}

impl QuantFormat for IQ3_S {
    const BLOCK_LAYOUT: (usize, usize) = (256, 110);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<256, 110>(values, output)?;
        use super::encode::{max_abs, odd_base, odd_code, signed_grid, store_half};
        use crate::loader::extra_grids::IQ3S;
        let scales: [f32; 8] =
            std::array::from_fn(|group| max_abs(&values[group * 32..(group + 1) * 32]) / 15.0);
        output.fill(0);
        let base = store_half(output, 0, odd_base(&scales, 15, 1.0))?;
        for (group, values) in values.chunks_exact(32).enumerate() {
            let code = odd_code(scales[group], base, 15, 1.0);
            let scale = base * f32::from(2 * code + 1);
            output[106 + group / 2] |= code << (4 * (group % 2));
            for (quartet, values) in values.chunks_exact(4).enumerate() {
                let (index, signs) = signed_grid(values, &IQ3S, u32::to_le_bytes, scale, false);
                let slot = group * 8 + quartet;
                output[2 + slot] = index as u8;
                output[66 + group] |= ((index >> 8) as u8) << quartet;
                output[74 + slot / 2] |= signs << (4 * (slot % 2));
            }
        }
        Ok(())
    }
}
