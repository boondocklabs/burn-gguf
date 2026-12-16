use super::bytes::{byte, read_f16_le, read_u16_le};
use super::tables::{IQ2S, IQ2XS, IQ2XXS};
use super::{GGMLType, GgufFormat};
use super::{
    bytes::read_u32_le,
    tables::{lookup_byte, sign_pattern, signed_grid_value, signed_grid4},
};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `IQ2_XXS` layout.
pub struct IQ2_XXS;

impl GgufFormat for IQ2_XXS {
    const GGML_TYPE: GGMLType = GGMLType::IQ2_XXS;
}

/// Type marker for the GGUF `IQ2_XS` layout.
pub struct IQ2_XS;

impl GgufFormat for IQ2_XS {
    const GGML_TYPE: GGMLType = GGMLType::IQ2_XS;
}

/// Type marker for the GGUF `IQ2_S` layout.
pub struct IQ2_S;

impl GgufFormat for IQ2_S {
    const GGML_TYPE: GGMLType = GGMLType::IQ2_S;
}

#[cube]
impl QuantFormat for IQ2_XXS {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let tables = tables.unwrap();
        let block = index / 256 * 66;
        let group = (index % 256) / 32;
        let octet = (index % 32) / 8;
        let lane = index % 8;
        let bits = read_u32_le(raw, block + 6 + 8 * group);
        let signs = sign_pattern(bits >> u32::cast_from(7 * octet));
        let scale = (read_f16_le(raw, block) * (0.5f32 + f32::cast_from(bits >> 28))) * 0.25f32;
        let code = byte(raw, block + 2 + 8 * group + octet);
        let value = scale * f32::cast_from(lookup_byte(tables, comptime!(IQ2XXS) + 2 * code, lane));
        T::cast_from(select(
            (signs >> u32::cast_from(lane)) & 1 == 0,
            value,
            -value,
        ))
    }
}

#[cube]
impl QuantFormat for IQ2_XS {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let (word, signs, scale) = xs_grid(raw, tables.unwrap(), index);
        T::cast_from(signed_grid_value(word, signs, scale, index % 4))
    }
}

#[cube]
fn xs_grid(raw: &Tensor<u8>, tables: &Tensor<u32>, index: usize) -> (u32, u32, f32) {
    let block = index / 256 * 74;
    let in_block = index % 256;
    let group = in_block / 32;
    let octet = in_block % 32 / 8;
    let half = in_block % 8 / 4;
    let packed = u32::cast_from(read_u16_le(raw, block + 2 + 2 * (in_block / 8)));
    let signs = sign_pattern(packed >> 9) >> u32::cast_from(4 * half);
    let scale = (byte(raw, block + 66 + group) >> (4 * (octet / 2))) & 15;
    let factor = (read_f16_le(raw, block) * (0.5f32 + f32::cast_from(scale))) * 0.25f32;
    let code = usize::cast_from(packed & 511);
    (tables[comptime!(IQ2XS) + 2 * code + half], signs, factor)
}

#[cube]
pub(super) fn decode_xs_quartet<T: Float>(
    raw: &Tensor<u8>,
    tables: &Tensor<u32>,
    index: usize,
) -> Vector<T, Const<4>> {
    let (word, signs, scale) = xs_grid(raw, tables, index);
    signed_grid4::<T>(word, signs, scale)
}

#[cube]
impl QuantFormat for IQ2_S {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let tables = tables.unwrap();
        let block = index / 256 * 82;
        let group = (index % 256) / 32;
        let octet = (index % 32) / 8;
        let lane = index % 8;
        let high = (byte(raw, block + 66 + group) >> (2 * octet)) & 3;
        let code = byte(raw, block + 2 + 4 * group + octet) | (high << 8);
        let signs = byte(raw, block + 34 + 4 * group + octet);
        let scale = (byte(raw, block + 74 + group) >> (4 * (octet / 2))) & 15;
        let factor = (read_f16_le(raw, block) * (0.5f32 + f32::cast_from(scale))) * 0.25f32;
        let value = factor * f32::cast_from(lookup_byte(tables, comptime!(IQ2S) + 2 * code, lane));
        T::cast_from(select((signs >> lane) & 1 == 0, value, -value))
    }
}
