use super::block_dot::{BlockDotFormat, DotWord, Int8MmaFormat};
use super::bytes::{byte, nibble};
use super::bytes::{read_f16_le, read_u32_le};
use super::{
    GGMLType, GgufFormat,
    k_quants::{read_group_nibble, read_scale_min},
};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `Q4_0` layout.
pub struct Q4_0;

impl GgufFormat for Q4_0 {
    const GGML_TYPE: GGMLType = GGMLType::Q4_0;
}

/// Type marker for the GGUF `Q4_1` layout.
pub struct Q4_1;

impl GgufFormat for Q4_1 {
    const GGML_TYPE: GGMLType = GGMLType::Q4_1;
}

/// GGUF `Q4_K` layout. Decoding uses FP32 arithmetic and converts the result
/// to the requested floating-point type.
pub struct Q4_K;

impl GgufFormat for Q4_K {
    const GGML_TYPE: GGMLType = GGMLType::Q4_K;
}

#[cube]
impl QuantFormat for Q4_K {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        // Each 256-value block holds two FP16 factors, 12 bytes of group
        // metadata, and 128 bytes of quantized values.
        let block = (index / 256) * 144;
        let group = (index % 256) / 32;
        let lane = index % 32;
        let code = read_group_nibble(raw, block + 16, group, lane);
        let (scale, min) = read_scale_min(raw, block, group);
        T::cast_from(scale * f32::cast_from(code) - min)
    }
}

#[cube]
impl QuantFormat for Q4_0 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 32 * 18;
        let lane = index % 32;
        let code = nibble(raw, block + 2, lane, 16);
        let scale = read_f16_le(raw, block);
        T::cast_from(scale * (f32::cast_from(code) - 8.0f32))
    }
}

#[cube]
impl QuantFormat for Q4_1 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 32 * 20;
        let lane = index % 32;
        let code = nibble(raw, block + 4, lane, 16);
        let scale = read_f16_le(raw, block);
        T::cast_from(scale * f32::cast_from(code) + read_f16_le(raw, block + 2))
    }
}

/// Device-only Q4_0 repack with the scales first and each nibble byte
/// contiguous across the selected number of blocks.
pub(crate) struct InterleavedQ4<const BLOCKS: usize>;

#[cube]
impl<const BLOCKS: usize> QuantFormat for InterleavedQ4<BLOCKS> {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let blocks = comptime!(BLOCKS);
        let tile = index / (32 * blocks) * (18 * blocks);
        let block = index / 32 % blocks;
        let lane = index % 32;
        let payload = tile + 2 * blocks + blocks * (lane % 16) + block;
        let code = (byte(raw, payload) >> (4 * (lane / 16))) & 15;
        T::cast_from(read_f16_le(raw, tile + 2 * block) * (f32::cast_from(code) - 8.0f32))
    }
}

impl Int8MmaFormat for Q4_K {
    const SCALE_GROUP: usize = 32;
    const ALIGNED_BLOCK_WORDS: Option<usize> = Some(36);
}

#[cube]
impl BlockDotFormat for Q4_K {
    fn read_pair(raw: &[u32], block: usize, pair: usize, quartet: usize) -> (DotWord, DotWord) {
        let base = block * 36;
        let d = raw[base];
        let block_scale = f32::cast_from(half::f16::reinterpret(u16::cast_from(d)));
        let block_min = f32::cast_from(half::f16::reinterpret(u16::cast_from(d >> 16)));
        let shift = u32::cast_from((pair % 2) * 16);
        let s = raw[base + 1] >> shift;
        let m = raw[base + 2] >> shift;
        let extra = raw[base + 3] >> shift;
        let (scales, mins) = if pair < 2 {
            (s & 0x3f3fu32, m & 0x3f3fu32)
        } else {
            (
                (extra & 0x0f0fu32) | ((s & 0xc0c0u32) >> 2),
                ((extra >> 4) & 0x0f0fu32) | ((m & 0xc0c0u32) >> 2),
            )
        };
        let packed = raw[base + 4 + pair * 8 + quartet];
        (
            DotWord {
                codes: packed & 0x0f0f0f0fu32,
                scale: block_scale * f32::cast_from(scales & 255u32),
                bias: -block_min * f32::cast_from(mins & 255u32),
            },
            DotWord {
                codes: (packed >> 4) & 0x0f0f0f0fu32,
                scale: block_scale * f32::cast_from((scales >> 8) & 255u32),
                bias: -block_min * f32::cast_from((mins >> 8) & 255u32),
            },
        )
    }
}

#[cube]
pub(super) fn decode_quartet<T: Float>(raw: &Tensor<u8>, index: usize) -> Vector<T, Const<4>> {
    let block = index / 256 * 144;
    let group = (index % 256) / 32;
    let lane = index % 32;
    let codes =
        read_u32_le(raw, block + 16 + (group / 2) * 32 + lane) >> u32::cast_from(4 * (group % 2));
    let (scale, min) = read_scale_min(raw, block, group);
    let mut values = Vector::<T, Const<4>>::empty();
    #[unroll]
    for i in 0usize..4 {
        let code = (codes >> u32::cast_from(8 * i)) & 15u32;
        values.insert(i, T::cast_from(scale * f32::cast_from(code) - min));
    }
    values
}
