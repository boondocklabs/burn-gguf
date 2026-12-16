//! Word-oriented access to the codes and affine factors of K-quant blocks.

use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;
use half::f16;

#[derive(CubeType)]
pub(crate) struct DotWord {
    pub codes: u32,
    pub scale: f32,
    pub bias: f32,
}

/// Two neighboring 32-value groups from a 256-value quant block. Each
/// invocation reads four consecutive codes per group.
#[cube]
pub(crate) trait BlockDotFormat: QuantFormat {
    fn read_pair(raw: &[u32], block: usize, pair: usize, quartet: usize) -> (DotWord, DotWord);
}

/// A format whose unsigned codes fit into signed INT8 MMA operands.
/// Groups of 32 use one affine dot. Groups of 16 use two centered partial dots.
pub(crate) trait Int8MmaFormat: BlockDotFormat {
    /// Number of consecutive codes that share a scale, either 16 or 32.
    const SCALE_GROUP: usize;
    /// Code representing zero for 16-value groups. Their bias is fully
    /// determined by this zero point and the group scale.
    const ZERO_POINT: u32 = 0;
    /// Number of words in a 256-value block when it can be copied as
    /// 16-byte vectors. Each block and the start of its storage must align.
    const ALIGNED_BLOCK_WORDS: Option<usize> = None;
}

#[cube]
pub(super) fn half_at(raw: &[u32], byte: usize) -> f32 {
    let value = raw[byte / 4] >> u32::cast_from(8 * (byte % 4));
    f32::cast_from(f16::reinterpret(u16::cast_from(value)))
}

/// A word of byte-packed codes, starting on at least a two-byte boundary.
/// Both aligned words must be readable. Q6_K has trailing metadata after its codes.
#[cube]
pub(super) fn word_at(raw: &[u32], byte: usize) -> u32 {
    let word = raw[byte / 4];
    let next = raw[byte / 4 + 1];
    select(byte % 4 == 0, word, (word >> 16) | (next << 16))
}
