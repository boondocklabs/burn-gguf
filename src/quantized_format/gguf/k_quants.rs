use super::bytes::read_f16_le;
use cubecl::prelude::*;

/// The shared Q4_K and Q5_K header stores two FP16 factors and eight pairs
/// of six-bit group scales and minima.
#[cube]
pub(super) fn read_scale_min(raw: &Tensor<u8>, block: usize, group: usize) -> (f32, f32) {
    let metadata = block + 4;
    let (scale_code, min_code) = if group < 4 {
        (
            u32::cast_from(raw[metadata + group]) & 0x3f,
            u32::cast_from(raw[metadata + group + 4]) & 0x3f,
        )
    } else {
        // Groups 4–7 share a byte for the low nibbles. Their high two bits
        // sit above the six-bit values used by groups 0–3.
        let low = u32::cast_from(raw[metadata + group + 4]);
        let scale_high = u32::cast_from(raw[metadata + group - 4]) >> 6;
        let min_high = u32::cast_from(raw[metadata + group]) >> 6;
        (
            (low & 0x0f) | (scale_high << 4),
            (low >> 4) | (min_high << 4),
        )
    };

    let scale = read_f16_le(raw, block) * f32::cast_from(scale_code);
    let min = read_f16_le(raw, block + 2) * f32::cast_from(min_code);
    (scale, min)
}

#[cube]
pub(super) fn read_group_nibble(
    raw: &Tensor<u8>,
    payload: usize,
    group: usize,
    lane: usize,
) -> u32 {
    // Each 32-byte stripe packs the even group low and the odd group high.
    let packed = u32::cast_from(raw[payload + (group / 2) * 32 + lane]);
    (packed >> u32::cast_from(4 * (group % 2))) & 0x0f
}
