use super::bytes::{byte, read_f16_le, read_u16_le};
use super::tables::lookup_byte;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::QuantFormat;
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
impl QuantFormat for IQ1_S {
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
impl QuantFormat for IQ1_M {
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
