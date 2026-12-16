use cubecl::prelude::*;
use half::f16;

#[cube]
pub(super) fn read_u16_le(raw: &Tensor<u8>, offset: usize) -> u16 {
    let bits = u32::cast_from(raw[offset]) | (u32::cast_from(raw[offset + 1]) << 8);
    u16::cast_from(bits)
}

#[cube]
pub(super) fn read_f16_le(raw: &Tensor<u8>, offset: usize) -> f32 {
    f32::cast_from(f16::reinterpret(read_u16_le(raw, offset)))
}

#[cube]
pub(super) fn read_u32_le(raw: &Tensor<u8>, offset: usize) -> u32 {
    u32::cast_from(read_u16_le(raw, offset)) | (u32::cast_from(read_u16_le(raw, offset + 2)) << 16)
}

#[cube]
pub(super) fn byte(raw: &Tensor<u8>, index: usize) -> usize {
    usize::cast_from(raw[index])
}

#[cube]
pub(super) fn nibble(raw: &Tensor<u8>, offset: usize, lane: usize, width: usize) -> usize {
    (byte(raw, offset + lane % width) >> (4 * (lane / width))) & 15
}

#[cube]
fn round_even(kept: u32, guard: u32, sticky: bool) -> u32 {
    kept + select(guard != 0 && (sticky || (kept & 1) != 0), 1u32, 0u32)
}

#[cube]
pub(super) fn rounded_right(lo: u32, hi: u32, shift: u32) -> u32 {
    if shift < 32 {
        let kept = (hi << (32 - shift)) | (lo >> shift);
        let guard = (lo >> (shift - 1)) & 1;
        let sticky = (lo & ((1u32 << (shift - 1)) - 1)) != 0;
        round_even(kept, guard, sticky)
    } else if shift == 32 {
        round_even(hi, lo >> 31, (lo & 0x7fffffff) != 0)
    } else {
        let s = shift - 32;
        let kept = hi >> s;
        let guard = (hi >> (s - 1)) & 1;
        let sticky = lo != 0 || (hi & ((1u32 << (s - 1)) - 1)) != 0;
        round_even(kept, guard, sticky)
    }
}
