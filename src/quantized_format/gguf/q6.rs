use super::block_dot::{BlockDotFormat, DotWord, Int8MmaFormat, half_at, word_at};
use super::{
    GGMLType, GgufFormat,
    bytes::{read_f16_le, read_u32_le},
};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `Q6_K` layout.
pub struct Q6_K;

/// Device layout with the two FP16 factors moved behind both 208-byte payloads.
pub(crate) struct Q6_KPairAligned;

pub(crate) const Q6_K_PAIR_ALIGNED_ID: u32 = u32::MAX - 2;
pub(crate) const Q6_K_PAIR_BYTES: usize = 420;

pub(crate) fn align_q6_k_pairs(bytes: &mut [u8]) {
    for pair in bytes.chunks_exact_mut(Q6_K_PAIR_BYTES) {
        pair[208..418].rotate_left(2);
    }
}

pub(crate) fn restore_q6_k_pairs(bytes: &mut [u8]) {
    for pair in bytes.chunks_exact_mut(Q6_K_PAIR_BYTES) {
        pair[208..418].rotate_right(2);
    }
}

#[cube]
fn offsets(block: usize, #[comptime] aligned: bool) -> (usize, usize) {
    if comptime!(aligned) {
        let base = block / 2 * Q6_K_PAIR_BYTES;
        let within_pair = block % 2;
        (base + within_pair * 208, base + 416 + within_pair * 2)
    } else {
        (block * 210, block * 210 + 208)
    }
}

impl GgufFormat for Q6_K {
    const GGML_TYPE: GGMLType = GGMLType::Q6_K;
}

#[cube]
impl QuantDecode for Q6_K {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        dequantize_value::<T>(raw, index, false)
    }
}

#[cube]
impl QuantDecode for Q6_KPairAligned {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        dequantize_value::<T>(raw, index, true)
    }
}

#[cube]
fn dequantize_value<T: Float>(raw: &Tensor<u8>, index: usize, #[comptime] aligned: bool) -> T {
    let (block, factor_offset) = offsets(index / 256, aligned);
    let half = (index % 256) / 128;
    let group = (index % 128) / 32;
    let lane = index % 32;

    // Each half interleaves the low nibbles of groups 0/2 and 1/3.
    // One high-bits byte per lane holds two bits for each group.
    let packed_low = u32::cast_from(raw[block + half * 64 + (group % 2) * 32 + lane]);
    let low = (packed_low >> u32::cast_from(4 * (group / 2))) & 0x0f;
    let packed_high = u32::cast_from(raw[block + 128 + half * 32 + lane]);
    let high = (packed_high >> u32::cast_from(2 * group)) & 0x03;
    let code = i32::cast_from(low | (high << 4)) - 32;

    // Every 16 values share a signed scale byte.
    let scale_byte = raw[block + 192 + half * 8 + group * 2 + lane / 16];
    let scale = f32::cast_from(i8::reinterpret(scale_byte));
    let factor = read_f16_le(raw, factor_offset);
    T::cast_from((factor * scale) * f32::cast_from(code))
}

impl Int8MmaFormat for Q6_K {
    const SCALE_GROUP: usize = 16;
    const ZERO_POINT: u32 = 32;
}

impl Int8MmaFormat for Q6_KPairAligned {
    const SCALE_GROUP: usize = Q6_K::SCALE_GROUP;
    const ZERO_POINT: u32 = Q6_K::ZERO_POINT;
}

#[cube]
impl BlockDotFormat for Q6_K {
    fn read_pair(raw: &[u32], block: usize, pair: usize, quartet: usize) -> (DotWord, DotWord) {
        read_pair(raw, block, pair, quartet, false)
    }
}

#[cube]
impl BlockDotFormat for Q6_KPairAligned {
    fn read_pair(raw: &[u32], block: usize, pair: usize, quartet: usize) -> (DotWord, DotWord) {
        read_pair(raw, block, pair, quartet, true)
    }
}

#[cube]
fn read_word(raw: &[u32], byte: usize, #[comptime] aligned: bool) -> u32 {
    if comptime!(aligned) {
        raw[byte / 4]
    } else {
        word_at(raw, byte)
    }
}

#[cube]
fn read_pair(
    raw: &[u32],
    block: usize,
    pair: usize,
    quartet: usize,
    #[comptime] aligned: bool,
) -> (DotWord, DotWord) {
    let (base, factor_offset) = offsets(block, aligned);
    let half_offset = (pair / 2) * 64;
    let shift = u32::cast_from((pair % 2) * 4);
    let offset = half_offset + quartet * 4;
    let high = read_word(raw, base + 128 + half_offset / 2 + quartet * 4, aligned) >> shift;
    let low_a = (read_word(raw, base + offset, aligned) >> shift) & 0x0f0f0f0fu32;
    let low_b = (read_word(raw, base + offset + 32, aligned) >> shift) & 0x0f0f0f0fu32;
    let code_a = low_a | ((high & 0x03030303u32) << 4);
    let code_b = low_b | (((high >> 2) & 0x03030303u32) << 4);
    let d = half_at(raw, factor_offset);
    // Both 16-value halves use this scale word, so the MMA path
    // can share its load between quartets.
    let metadata = read_word(raw, base + 192 + pair * 4, aligned);
    let scale_shift = u32::cast_from(quartet / 4 * 8);
    let scale_a = d * signed_byte(metadata >> scale_shift);
    let scale_b = d * signed_byte(metadata >> (scale_shift + 16));
    (
        DotWord {
            codes: code_a,
            scale: scale_a,
            bias: -32.0f32 * scale_a,
        },
        DotWord {
            codes: code_b,
            scale: scale_b,
            bias: -32.0f32 * scale_b,
        },
    )
}

#[cube]
fn signed_byte(value: u32) -> f32 {
    f32::cast_from(i8::reinterpret(u8::cast_from(value)))
}

#[cube]
pub(super) fn decode_quartet<T: Float>(
    raw: &Tensor<u8>,
    index: usize,
    #[comptime] aligned: bool,
) -> Vector<T, Const<4>> {
    let (block, factor_offset) = offsets(index / 256, aligned);
    let half = (index % 256) / 128;
    let group = (index % 128) / 32;
    let lane = index % 32;
    let low = read_u32_le(raw, block + half * 64 + (group % 2) * 32 + lane)
        >> u32::cast_from(4 * (group / 2));
    let high = read_u32_le(raw, block + 128 + half * 32 + lane) >> u32::cast_from(2 * group);
    let codes = (low & 0x0f0f0f0fu32) | ((high & 0x03030303u32) << 4);
    let scale = f32::cast_from(i8::reinterpret(
        raw[block + 192 + half * 8 + group * 2 + lane / 16],
    ));
    let scale = read_f16_le(raw, factor_offset) * scale;
    let mut values = Vector::<T, Const<4>>::empty();
    #[unroll]
    for i in 0usize..4 {
        let code = i32::cast_from((codes >> u32::cast_from(8 * i)) & 63u32) - 32;
        values.insert(i, T::cast_from(scale * f32::cast_from(code)));
    }
    values
}

impl QuantFormat for Q6_K {
    const BLOCK_LAYOUT: (usize, usize) = (256, 210);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<256, 210>(values, output)?;
        use super::encode::{code, max_abs, ratio, store_half};
        let scales: [f32; 16] =
            std::array::from_fn(|group| max_abs(&values[16 * group..16 * (group + 1)]) / 31.0);
        output.fill(0);
        let base = store_half(output, 208, max_abs(&scales) / 127.0)?;
        for (group, &scale) in scales.iter().enumerate() {
            output[192 + group] = code(scale, base, 127);
        }
        for (index, &value) in values.iter().enumerate() {
            let scale = base * f32::from(output[192 + index / 16]);
            let code = (ratio(value, scale).round().clamp(-32.0, 31.0) + 32.0) as u8;
            let half = index / 128;
            let group = index % 128 / 32;
            let lane = index % 32;
            output[half * 64 + (group % 2) * 32 + lane] |= (code & 15) << (4 * (group / 2));
            output[128 + half * 32 + lane] |= (code >> 4) << (2 * group);
        }
        Ok(())
    }
}

impl QuantFormat for Q6_KPairAligned {
    const BLOCK_LAYOUT: (usize, usize) = (512, 420);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<512, 420>(values, output)?;
        for (source, block) in values.chunks_exact(256).zip(output.chunks_exact_mut(210)) {
            Q6_K::quantize(source, block)?;
        }
        align_q6_k_pairs(output);
        Ok(())
    }
}
