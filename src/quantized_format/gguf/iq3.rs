use super::bytes::byte;
use super::bytes::read_f16_le;
use super::tables::{IQ3S, IQ3XXS};
use super::{GGMLType, GgufFormat};
use super::{
    bytes::read_u32_le,
    tables::{lookup_byte, sign_pattern, signed_grid_value, signed_grid4},
};
use crate::quantized_format::QuantFormat;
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
impl QuantFormat for IQ3_XXS {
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
impl QuantFormat for IQ3_S {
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
