//! Independent host decoding for GGUF layouts outside the base loader.
//! GGML layouts and reference arithmetic are derived from llama.cpp (MIT).
//! See GGML-LICENSE.

use super::{
    extra_grids::{IQ2XS, IQ3S},
    iq_tables::KVALUES_IQ4NL,
    iq1_grid::IQ1_GRID,
    validate_quantized_bytes,
};
use crate::error::EngineError;
use burn::tensor::{Bytes, DType, Shape, TensorData};
use gguf_rs::GGMLType;

#[inline]
fn b(raw: &[u8], i: usize) -> usize {
    raw[i] as usize
}
#[inline]
fn short(raw: &[u8], p: usize) -> usize {
    u16::from_le_bytes([raw[p], raw[p + 1]]) as usize
}
#[inline]
fn word(raw: &[u8], p: usize) -> usize {
    u32::from_le_bytes(raw[p..p + 4].try_into().unwrap()) as usize
}
#[inline]
fn hf(raw: &[u8], p: usize) -> f32 {
    half::f16::from_bits(short(raw, p) as u16).to_f32()
}
#[inline]
fn fb(x: usize) -> f32 {
    f32::from_bits(x as u32)
}
#[inline]
fn fl(x: usize) -> f32 {
    x as f32
}
#[inline]
fn si8(x: usize) -> f32 {
    x as i8 as f32
}
#[inline]
fn si16(x: usize) -> f32 {
    x as i16 as f32
}
#[inline]
fn si32(x: usize) -> f32 {
    x as i32 as f32
}
#[inline]
fn grid(table: usize, i: usize, lane: usize) -> usize {
    match table {
        17 => IQ2XS[i].to_le_bytes()[lane] as usize,
        19 => IQ1_GRID[i].to_le_bytes()[lane] as usize,
        20 => KVALUES_IQ4NL[i] as u8 as usize,
        21 => IQ3S[i].to_le_bytes()[lane] as usize,
        _ => unreachable!(),
    }
}

pub(crate) const fn supports(format: u32) -> bool {
    matches!(format, 2 | 3 | 6 | 7 | 9 | 10 | 11 | 15 | 17 | 19 | 20 | 21 | 24..=26 | 30 | 34 | 35 | 39..=43)
}
#[inline]
fn extra_weight(raw: &[u8], i: usize, format: u32) -> f32 {
    if format == 2 || format == 3 || format == 6 || format == 7 {
        let stride = match format {
            2 => 18usize,
            3 => 20usize,
            6 => 22usize,
            _ => 24usize,
        };
        let affine = format == 3 || format == 7;
        let five = format == 6 || format == 7;
        let header = if affine { 4usize } else { 2usize };
        let payload = if five { header + 4 } else { header };
        let p = i / 32 * stride;
        let j = i % 32;
        let mut q = (b(raw, p + payload + j % 16) >> (4 * (j / 16))) & 15;
        if five {
            q |= ((b(raw, p + header + j / 8) >> (j % 8)) & 1) << 4;
        }
        let value = hf(raw, p) * fl(q);
        if affine {
            value + hf(raw, p + 2)
        } else {
            let bias = if five { 16usize } else { 8usize };
            hf(raw, p) * (fl(q) - fl(bias))
        }
    } else if format == 9 {
        let p = i / 32 * 36;
        hf(raw, p) * si8(b(raw, p + 4 + i % 32))
    } else if format == 10 || format == 11 {
        let p = i / 256 * if format == 10 { 84usize } else { 110usize };
        let j = i % 256;
        let off = j / 128 * 32 + j % 32;
        let shift = 2 * ((j % 128) / 32);
        let g = j / 16;
        if format == 10 {
            let sc = b(raw, p + g);
            let q = (b(raw, p + 16 + off) >> shift) & 3;
            (hf(raw, p + 80) * fl(sc & 15)) * fl(q) - hf(raw, p + 82) * fl(sc >> 4)
        } else {
            let q = (b(raw, p + 32 + off) >> shift) & 3;
            let h = (b(raw, p + j % 32) >> (j / 32)) & 1;
            let lo = (b(raw, p + 96 + g % 8) >> (4 * (g / 8))) & 15;
            let hi = (b(raw, p + 104 + g % 4) >> (2 * (g / 4))) & 3;
            let sc = fl(lo | (hi << 4)) - 32.0f32;
            (hf(raw, p + 108) * sc) * (fl(q) - 4.0f32 * fl(h ^ 1))
        }
    } else if format == 15 {
        let p = i / 256 * 292;
        fb(word(raw, p)) * si8(b(raw, p + 4 + i % 256))
    } else if format == 17 || format == 19 || format == 21 {
        let stride = match format {
            17 => 74usize,
            19 => 50usize,
            _ => 110usize,
        };
        let p = i / 256 * stride;
        let j = i % 256;
        let g = j / 32;
        let o = (j % 32) / 8;
        let lane = j % 8;
        let d = hf(raw, p);
        if format == 17 {
            let packed = short(raw, p + 2 + 2 * (j / 8));
            let sc = (b(raw, p + 66 + g) >> (4 * (o / 2))) & 15;
            let signs = sign_bits(packed >> 9);
            let magnitude =
                (d * (0.5f32 + fl(sc)) * 0.25f32) * fl(grid(17usize, packed & 511, lane));
            if (signs >> lane) & 1 == 0 {
                magnitude
            } else {
                -magnitude
            }
        } else if format == 19 {
            let high = short(raw, p + 34 + 2 * g);
            let idx = b(raw, p + 2 + j / 8) | (((high >> (3 * o)) & 7) << 8);
            let delta = if high & 0x8000 == 0 {
                0.125f32
            } else {
                -0.125f32
            };
            (d * fl(2 * ((high >> 12) & 7) + 1)) * (si8(grid(19usize, idx, lane)) + delta)
        } else {
            let q = (j % 32) / 4;
            let idx = b(raw, p + 2 + j / 4) | (((b(raw, p + 66 + g) >> q) & 1) << 8);
            let sc = (b(raw, p + 106 + g / 2) >> (4 * (g % 2))) & 15;
            let signs = b(raw, p + 74 + j / 8);
            let magnitude = (d * fl(1 + 2 * sc)) * fl(grid(21usize, idx, lane % 4));
            if (signs >> lane) & 1 == 0 {
                magnitude
            } else {
                -magnitude
            }
        }
    } else if format == 20 {
        let p = i / 32 * 18;
        let j = i % 32;
        let q = (b(raw, p + 2 + j % 16) >> (4 * (j / 16))) & 15;
        hf(raw, p) * si8(grid(20usize, q, 0usize))
    } else if format == 24 {
        si8(b(raw, i))
    } else if format == 25 {
        si16(short(raw, i * 2))
    } else if format == 26 {
        si32(word(raw, i * 4))
    } else if format == 30 {
        fb(short(raw, i * 2) << 16)
    } else if format == 34 || format == 35 {
        let p = i / 256 * if format == 34 { 54usize } else { 66usize };
        let j = i % 256;
        if format == 34 {
            let mut at = j % 32;
            let mut n = j / 32;
            if j >= 240 {
                at = 48 + (j - 240) % 4;
                n = (j - 240) / 4;
            } else if j >= 160 {
                at = 32 + (j - 160) % 16;
                n = (j - 160) / 16;
            }
            let mul = if n == 0 {
                1usize
            } else if n == 1 {
                3usize
            } else if n == 2 {
                9usize
            } else if n == 3 {
                27usize
            } else {
                81usize
            };
            let digit = (((b(raw, p + at) * mul) & 255) * 3) >> 8;
            (fl(digit) - 1.0f32) * hf(raw, p + 52)
        } else {
            let q = (b(raw, p + j / 128 * 32 + j % 32) >> (2 * ((j % 128) / 32))) & 3;
            (fl(q) - 1.0f32) * hf(raw, p + 64)
        }
    } else if format == 39 || format == 40 {
        if format == 39 {
            let p = i / 32 * 17;
            let j = i % 32;
            let e = b(raw, p);
            let q = (b(raw, p + 1 + j % 16) >> (4 * (j / 16))) & 15;
            if e < 2 {
                // Construct the exact result bits: Metal fast math
                // may flush or reassociate an FP32 subnormal scale.
                let units = fp4_magnitude(q) << e;
                let bits = if units < 8 {
                    units << 21
                } else if units < 16 {
                    0x01000000usize | ((units - 8) << 20)
                } else {
                    0x01800000usize | ((units - 16) << 19)
                };
                let sign = if units != 0 && q & 8 != 0 {
                    0x80000000usize
                } else {
                    0usize
                };
                fb(bits | sign)
            } else {
                fb((e - 1) << 23) * fp4(q)
            }
        } else {
            let p = i / 64 * 36;
            let j = i % 16;
            let sub = (i % 64) / 16;
            let e = b(raw, p + sub);
            let d = if e == 0 || e == 127 {
                0.0f32
            } else {
                fp8_magnitude(e & 127) * 0.5f32
            };
            d * fp4((b(raw, p + 4 + 8 * sub + j % 8) >> (4 * (j / 8))) & 15)
        }
    } else if format == 41 || format == 42 {
        if format == 41 {
            let p = i / 128 * 18;
            let j = i % 128;
            let scale = hf(raw, p);
            if (b(raw, p + 2 + j / 8) >> (j % 8)) & 1 == 0 {
                -scale
            } else {
                scale
            }
        } else {
            let p = i / 64 * 18;
            let j = i % 64;
            let q = (b(raw, p + 2 + j / 4) >> (2 * (j % 4))) & 3;
            (fl(q) - 1.0f32) * hf(raw, p)
        }
    } else if format == 43 {
        let x = b(raw, i);
        if x & 127 == 127 {
            fb(0x7fc00000usize)
        } else {
            let magnitude = fp8_magnitude(x & 127);
            if x & 128 == 0 { magnitude } else { -magnitude }
        }
    } else {
        fb(0usize)
    }
}

#[inline]
fn fp4_magnitude(q: usize) -> usize {
    let n = q & 7;
    if n < 4 {
        n
    } else {
        (2usize + (n & 1)) << (n / 2 - 1)
    }
}

#[inline]
fn fp4(q: usize) -> f32 {
    let mag = fp4_magnitude(q);
    let val = fl(mag);
    if q & 8 == 0 || mag == 0 { val } else { -val }
}

#[inline]
fn fp8_magnitude(x: usize) -> f32 {
    let exp = (x >> 3) & 15;
    let man = x & 7;
    if exp == 0 {
        fl(man) * 0.001953125f32
    } else {
        fb(((exp + 120) << 23) | (man << 20))
    }
}

#[inline]
fn sign_bits(bits: usize) -> usize {
    let bits = bits & 127;
    let p = bits ^ (bits >> 4);
    let p = p ^ (p >> 2);
    let p = p ^ (p >> 1);
    bits | ((p & 1) << 7)
}

pub(super) fn decode(
    bytes: &[u8],
    shape: Shape,
    kind: GGMLType,
) -> Result<TensorData, EngineError> {
    let Some((block, size)) = kind.block_layout() else {
        return Err(EngineError::UnsupportedGgmlType(kind));
    };
    let n = validate_quantized_bytes(bytes, &shape, block, size)?;
    let dtype = match kind {
        GGMLType::I8 => Some(DType::I8),
        GGMLType::I16 => Some(DType::I16),
        GGMLType::I32 => Some(DType::I32),
        GGMLType::I64 => Some(DType::I64),
        GGMLType::F64 => Some(DType::F64),
        GGMLType::BF16 => Some(DType::BF16),
        _ => None,
    };
    if let Some(dtype) = dtype {
        let mut native = bytes.to_vec();
        if cfg!(target_endian = "big") {
            for value in native.chunks_exact_mut(size) {
                value.reverse();
            }
        }
        return Ok(TensorData::from_bytes(
            Bytes::from_bytes_vec(native),
            shape,
            dtype,
        ));
    }
    let format = kind as u32;
    if !supports(format) {
        return Err(EngineError::UnsupportedGgmlType(
            GGMLType::try_from(format).map_err(|_| EngineError::UnknownGgmlType(format))?,
        ));
    }
    Ok(TensorData::new(
        (0..n)
            .map(|i| extra_weight(bytes, i, format))
            .collect::<Vec<_>>(),
        shape,
    ))
}
