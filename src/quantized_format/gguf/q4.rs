use super::block_dot::{BlockDotFormat, DotWord, Int8MmaFormat};
use super::bytes::{byte, nibble};
use super::bytes::{read_f16_le, read_u32_le};
use super::{
    GGMLType, GgufFormat,
    k_quants::{read_group_nibble, read_scale_min},
};
use crate::quantized_format::{QuantDecode, QuantFormat};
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
impl QuantDecode for Q4_K {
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
impl QuantDecode for Q4_0 {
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
impl QuantDecode for Q4_1 {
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
impl<const BLOCKS: usize> QuantDecode for InterleavedQ4<BLOCKS> {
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

// The INT8 kernel consumes 256 weights at a time. Eight consecutive
// Q4_0 blocks span 36 words, with a separate FP16 scale every 32 codes.
impl Int8MmaFormat for Q4_0 {
    const SCALE_GROUP: usize = 32;
    const ALIGNED_BLOCK_WORDS: Option<usize> = Some(36);
}

#[cube]
impl BlockDotFormat for Q4_0 {
    fn read_pair(raw: &[u32], block: usize, pair: usize, quartet: usize) -> (DotWord, DotWord) {
        // Two 18-byte blocks form one word-aligned pair. The first payload
        // starts halfway through a word, the second on a word boundary.
        let base = block * 36 + pair * 9;
        let j = quartet % 4;
        let a = (raw[base + j] >> 16) | (raw[base + j + 1] << 16);
        let b = raw[base + 5 + j];
        let shift = u32::cast_from((quartet / 4) * 4);
        let lo = f32::cast_from(half::f16::reinterpret(u16::cast_from(raw[base])));
        let hi = f32::cast_from(half::f16::reinterpret(u16::cast_from(raw[base + 4] >> 16)));
        (
            DotWord {
                codes: (a >> shift) & 0x0f0f0f0fu32,
                scale: lo,
                bias: -8.0f32 * lo,
            },
            DotWord {
                codes: (b >> shift) & 0x0f0f0f0fu32,
                scale: hi,
                bias: -8.0f32 * hi,
            },
        )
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
        decode_pair(
            raw,
            base,
            pair,
            quartet,
            raw[base],
            raw[base + 1],
            raw[base + 2],
            raw[base + 3],
        )
    }
}

/// A Q4_K block spans nine 16-byte vectors. Its first vector holds
/// both FP16 factors and all twelve bytes of group metadata.
#[cube]
pub(crate) fn read_pair_aligned(
    raw: &[u32],
    block: usize,
    pair: usize,
    quartet: usize,
) -> (DotWord, DotWord) {
    let header = raw.as_vectorized().with_vector_size::<Const<4>>()[block * 9];
    decode_pair(
        raw,
        block * 36,
        pair,
        quartet,
        header.extract(0usize),
        header.extract(1usize),
        header.extract(2usize),
        header.extract(3usize),
    )
}

#[cube]
fn decode_pair(
    raw: &[u32],
    base: usize,
    pair: usize,
    quartet: usize,
    d: u32,
    scales: u32,
    mins: u32,
    high: u32,
) -> (DotWord, DotWord) {
    let block_scale = f32::cast_from(half::f16::reinterpret(u16::cast_from(d)));
    let block_min = f32::cast_from(half::f16::reinterpret(u16::cast_from(d >> 16)));
    let shift = u32::cast_from((pair % 2) * 16);
    let s = scales >> shift;
    let m = mins >> shift;
    let extra = high >> shift;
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

impl QuantFormat for Q4_0 {
    const BLOCK_LAYOUT: (usize, usize) = (32, 18);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<32, 18>(values, output)?;
        use super::encode::{nibble, peak, store_half};
        let scale = peak(values) / -8.0;
        store_half(output, 0, scale)?;
        let inverse = if scale == 0.0 { 0.0 } else { scale.recip() };
        output[2..].fill(0);
        for (lane, &value) in values.iter().enumerate() {
            let code = ((value * inverse + 8.5) as u8).min(15);
            nibble(&mut output[2..], lane, 16, code);
        }
        Ok(())
    }
}

impl QuantFormat for Q4_1 {
    const BLOCK_LAYOUT: (usize, usize) = (32, 20);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<32, 20>(values, output)?;
        super::encode::pack_q4_q5(values, output, 4, true)?;
        Ok(())
    }
}

impl QuantFormat for Q4_K {
    const BLOCK_LAYOUT: (usize, usize) = (256, 144);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<256, 144>(values, output)?;
        super::encode::pack_k_affine(values, output, 4)?;
        Ok(())
    }
}

impl<const BLOCKS: usize> QuantFormat for InterleavedQ4<BLOCKS> {
    const BLOCK_LAYOUT: (usize, usize) = (32 * BLOCKS, 18 * BLOCKS);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        anyhow::ensure!(
            (values.len(), output.len()) == Self::BLOCK_LAYOUT,
            "invalid interleaved Q4_0 block"
        );
        let mut packed = [0; 18];
        for (block, values) in values.chunks_exact(32).enumerate() {
            Q4_0::quantize(values, &mut packed)?;
            output[2 * block..2 * block + 2].copy_from_slice(&packed[..2]);
            for (lane, &value) in packed[2..].iter().enumerate() {
                output[2 * BLOCKS + BLOCKS * lane + block] = value;
            }
        }
        Ok(())
    }
}
