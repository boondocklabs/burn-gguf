// Compatible with llama.cpp's IQ layouts and lookup grids. See iq_tables.rs
// for the upstream revision and GGML-LICENSE for the upstream MIT license.
use burn::tensor::{Shape, TensorData};
use half::f16;

use super::iq_tables::{IQ2S_GRID, IQ2XXS_GRID, IQ3XXS_GRID, KVALUES_IQ4NL};
use super::iq1_grid::IQ1_GRID;
use crate::error::EngineError;

fn read_scale(block: &[u8]) -> f32 {
    f16::from_le_bytes([block[0], block[1]]).to_f32()
}

fn read_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().unwrap())
}

// Seven stored sign bits plus a parity bit specify the eight signs.
fn signs(index: u32) -> u8 {
    let bits = (index & 127) as u8;
    bits | (((bits.count_ones() & 1) as u8) << 7)
}

fn signed(value: f32, signs: u8, lane: usize) -> f32 {
    if signs & (1 << lane) != 0 {
        -value
    } else {
        value
    }
}

pub(super) fn iq1_m_to_f32_tensordata(
    bytes: &[u8],
    shape: Shape,
) -> Result<TensorData, EngineError> {
    let numel = super::validate_quantized_bytes(bytes, &shape, 256, 56)?;
    let mut out = Vec::with_capacity(numel);
    for block in bytes.chunks_exact(56) {
        // Four scale words store an FP16 scale in their top nibbles and
        // four independent 3-bit multipliers each in their remaining bits.
        let scales: [u16; 4] =
            std::array::from_fn(|i| u16::from_le_bytes([block[48 + 2 * i], block[49 + 2 * i]]));
        let bits = scales
            .iter()
            .enumerate()
            .fold(0, |bits, (i, word)| bits | ((word >> 12) << (4 * i)));
        let d = f16::from_bits(bits).to_f32();
        for octet in 0..32 {
            let shift = if octet % 2 == 0 { 0 } else { 4 };
            let high = block[32 + octet / 2] >> shift;
            let index = usize::from(block[octet]) | (usize::from(high & 7) << 8);
            let delta = if high & 8 == 0 { 0.125 } else { -0.125 };
            let half_group = octet / 2;
            let code = (scales[half_group / 4] >> (3 * (half_group % 4))) & 7;
            let scale = d * f32::from(2 * code + 1);
            out.extend(
                IQ1_GRID[index]
                    .to_le_bytes()
                    .map(|lane| scale * (f32::from(lane as i8) + delta)),
            );
        }
    }
    Ok(TensorData::new(out, shape))
}

pub(super) fn iq2_xxs_to_f32_tensordata(
    bytes: &[u8],
    shape: Shape,
) -> Result<TensorData, EngineError> {
    let numel = super::validate_quantized_bytes(bytes, &shape, 256, 66)?;
    let mut out = Vec::with_capacity(numel);
    for block in bytes.chunks_exact(66) {
        let d = read_scale(block);
        for group in block[2..].chunks_exact(8) {
            let scale_signs = read_u32(&group[4..]);
            let scale = d * (0.5 + (scale_signs >> 28) as f32) * 0.25;
            for octet in 0..4 {
                let grid = IQ2XXS_GRID[group[octet] as usize].to_le_bytes();
                let sign = signs(scale_signs >> (7 * octet));
                for (lane, code) in grid.into_iter().enumerate() {
                    out.push(signed(scale * code as f32, sign, lane));
                }
            }
        }
    }
    Ok(TensorData::new(out, shape))
}

pub(super) fn iq2_s_to_f32_tensordata(
    bytes: &[u8],
    shape: Shape,
) -> Result<TensorData, EngineError> {
    let numel = super::validate_quantized_bytes(bytes, &shape, 256, 82)?;
    let mut out = Vec::with_capacity(numel);
    for block in bytes.chunks_exact(82) {
        let d = read_scale(block);
        let indices = &block[2..34];
        let signs = &block[34..66];
        let high = &block[66..74];
        let scales = &block[74..82];
        for group in 0..8 {
            for octet in 0..4 {
                let scale_code = (scales[group] >> (4 * (octet / 2))) & 15;
                let scale = d * (0.5 + scale_code as f32) * 0.25;
                let index = indices[group * 4 + octet] as usize
                    | ((((high[group] >> (2 * octet)) & 3) as usize) << 8);
                let grid = IQ2S_GRID[index].to_le_bytes();
                for (lane, code) in grid.into_iter().enumerate() {
                    out.push(signed(scale * code as f32, signs[group * 4 + octet], lane));
                }
            }
        }
    }
    Ok(TensorData::new(out, shape))
}

pub(super) fn iq3_xxs_to_f32_tensordata(
    bytes: &[u8],
    shape: Shape,
) -> Result<TensorData, EngineError> {
    let numel = super::validate_quantized_bytes(bytes, &shape, 256, 98)?;
    let mut out = Vec::with_capacity(numel);
    for block in bytes.chunks_exact(98) {
        let d = read_scale(block);
        let indices = &block[2..66];
        let scale_signs = &block[66..98];
        for group in 0..8 {
            let packed = read_u32(&scale_signs[group * 4..]);
            let scale = d * (0.5 + (packed >> 28) as f32) * 0.5;
            for octet in 0..4 {
                let sign = signs(packed >> (7 * octet));
                for quartet in 0..2 {
                    let index = indices[group * 8 + octet * 2 + quartet] as usize;
                    for (lane, code) in IQ3XXS_GRID[index].to_le_bytes().into_iter().enumerate() {
                        out.push(signed(scale * code as f32, sign, quartet * 4 + lane));
                    }
                }
            }
        }
    }
    Ok(TensorData::new(out, shape))
}

pub(super) fn iq4_xs_to_f32_tensordata(
    bytes: &[u8],
    shape: Shape,
) -> Result<TensorData, EngineError> {
    let numel = super::validate_quantized_bytes(bytes, &shape, 256, 136)?;
    let mut out = Vec::with_capacity(numel);
    for block in bytes.chunks_exact(136) {
        let d = read_scale(block);
        let high = u16::from_le_bytes([block[2], block[3]]);
        let low = &block[4..8];
        let codes = &block[8..];
        for group in 0..8 {
            let scale_code = ((low[group / 2] >> (4 * (group % 2))) & 15)
                | ((((high >> (2 * group)) & 3) as u8) << 4);
            let scale = d * (scale_code as i32 - 32) as f32;
            for nibble in 0..2 {
                for lane in 0..16 {
                    let code = (codes[group * 16 + lane] >> (4 * nibble)) & 15;
                    out.push(scale * KVALUES_IQ4NL[code as usize] as f32);
                }
            }
        }
    }
    Ok(TensorData::new(out, shape))
}
