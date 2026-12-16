//! Shared host-side block encoding primitives.
use super::GgufFormat;
use anyhow::{Result, ensure};
use half::{bf16, f16};

pub(super) fn block<'a, 'b, const N: usize, const M: usize>(
    input: &'a [f32],
    output: &'b mut [u8],
) -> Result<(&'a [f32; N], &'b mut [u8; M])> {
    ensure!(input.len() == N, "expected {N} input values");
    ensure!(output.len() == M, "expected {M} output bytes");
    ensure!(
        input.iter().all(|x| x.is_finite()),
        "non-finite source weight"
    );
    Ok((input.try_into().unwrap(), output.try_into().unwrap()))
}

/// Encode complete rows of little-endian BF16 weights.
pub fn quantize_bf16_rows<Q: GgufFormat>(input: &[u8], columns: usize) -> Result<Vec<u8>> {
    let (elements, bytes) = Q::BLOCK_LAYOUT;
    ensure!(
        columns > 0 && columns.is_multiple_of(elements),
        "unaligned {} rows",
        Q::GGML_TYPE
    );
    let row_bytes = columns
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("BF16 row size overflow"))?;
    ensure!(
        !input.is_empty() && input.len().is_multiple_of(row_bytes),
        "incomplete BF16 matrix"
    );
    let blocks = input.len() / 2 / elements;
    let len = blocks
        .checked_mul(bytes)
        .ok_or_else(|| anyhow::anyhow!("packed size overflow"))?;
    let mut result = vec![0; len];
    let mut values = vec![0.0; elements];
    for (source, output) in input
        .chunks_exact(elements * 2)
        .zip(result.chunks_exact_mut(bytes))
    {
        for (value, pair) in values.iter_mut().zip(source.chunks_exact(2)) {
            *value = bf16::from_le_bytes([pair[0], pair[1]]).to_f32();
        }
        Q::quantize(&values, output)?;
    }
    Ok(result)
}

pub(super) fn max_abs(values: &[f32]) -> f32 {
    values.iter().map(|x| x.abs()).fold(0.0, f32::max)
}

pub(super) fn peak(values: &[f32]) -> f32 {
    values.iter().copied().fold(
        0.0f32,
        |peak, x| {
            if x.abs() > peak.abs() { x } else { peak }
        },
    )
}

pub(super) fn min_max(values: &[f32]) -> (f32, f32) {
    values
        .iter()
        .copied()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), value| {
            (lo.min(value), hi.max(value))
        })
}

pub(super) fn store_half(output: &mut [u8], offset: usize, value: f32) -> Result<f32> {
    let half = f16::from_f32(value);
    ensure!(half.is_finite(), "unrepresentable FP16 scale or value");
    output[offset..offset + 2].copy_from_slice(&half.to_le_bytes());
    Ok(half.to_f32())
}

pub(super) fn ratio(value: f32, scale: f32) -> f32 {
    if scale == 0.0 { 0.0 } else { value / scale }
}

pub(super) fn code(value: f32, scale: f32, limit: u8) -> u8 {
    ratio(value, scale).round().clamp(0.0, f32::from(limit)) as u8
}

pub(super) fn nibble(output: &mut [u8], index: usize, stride: usize, value: u8) {
    output[index % stride] |= (value & 15) << (4 * (index / stride));
}

pub(super) fn e4m3_value(code: u8) -> f32 {
    let mantissa = u32::from(code & 7);
    let exponent = u32::from(code >> 3);
    if exponent == 0 {
        mantissa as f32 / 512.0
    } else {
        f32::from_bits(((exponent + 120) << 23) | (mantissa << 20))
    }
}

pub(super) fn e4m3_code(value: f32) -> u8 {
    let magnitude = value.abs();
    // Codes 0..=126 are monotonic. Break midpoint ties toward even code.
    let mut lo = 0;
    let mut hi = 126;
    while hi - lo > 1 {
        let mid = (hi + lo) / 2;
        if e4m3_value(mid) <= magnitude {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let midpoint = (e4m3_value(lo) + e4m3_value(hi)) * 0.5;
    let code = if magnitude > midpoint || (magnitude == midpoint && lo % 2 != 0) {
        hi
    } else {
        lo
    };
    code | (u8::from(value.is_sign_negative()) << 7)
}

pub(super) const E2M1: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0];

pub(super) fn nearest(value: f32, codes: &[f32]) -> u8 {
    codes
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (value - **a).abs().total_cmp(&(value - **b).abs()))
        .unwrap()
        .0 as u8
}

pub(super) fn pack_e2m1(values: &[f32], output: &mut [u8], scale: f32) {
    output.fill(0);
    for (lane, &value) in values.iter().enumerate() {
        let magnitude = nearest(ratio(value.abs(), scale), &E2M1);
        let code = magnitude | (u8::from(value.is_sign_negative() && magnitude != 0) << 3);
        nibble(output, lane, values.len() / 2, code);
    }
}

pub(super) fn pack_q4_q5(
    values: &[f32; 32],
    output: &mut [u8],
    bits: u8,
    affine: bool,
) -> Result<()> {
    let limit = (1u8 << bits) - 1;
    let (scale, offset, zero) = if affine {
        let (lo, hi) = min_max(values);
        let scale = store_half(output, 0, hi / f32::from(limit) - lo / f32::from(limit))?;
        let offset = store_half(output, 2, lo)?;
        (scale, offset, 0.0)
    } else {
        let zero = f32::from(1u8 << (bits - 1));
        let scale = store_half(output, 0, peak(values) / -zero)?;
        (scale, 0.0, zero)
    };
    let header = if affine { 4 } else { 2 };
    let low = header + if bits == 5 { 4 } else { 0 };
    output[header..].fill(0);
    for (lane, &value) in values.iter().enumerate() {
        let code = (ratio(value - offset, scale) + zero)
            .round()
            .clamp(0.0, f32::from(limit)) as u8;
        nibble(&mut output[low..], lane, 16, code);
        if bits == 5 {
            output[header + lane / 8] |= (code >> 4) << (lane % 8);
        }
    }
    Ok(())
}

pub(super) fn pack_k_affine(values: &[f32; 256], output: &mut [u8], bits: u8) -> Result<()> {
    let limit = (1 << bits) - 1;
    let mut scales = [0.0f32; 8];
    let mut minima = [0.0f32; 8];
    for (group, values) in values.chunks_exact(32).enumerate() {
        let (lo, hi) = min_max(values);
        let lo = lo.min(0.0);
        scales[group] = hi / f32::from(limit) - lo / f32::from(limit);
        minima[group] = -lo;
    }

    output.fill(0);
    let d = store_half(output, 0, max_abs(&scales) / 63.0)?;
    let dmin = store_half(output, 2, max_abs(&minima) / 63.0)?;
    let low = if bits == 5 { 48 } else { 16 };
    for (group, values) in values.chunks_exact(32).enumerate() {
        let scale = code(scales[group], d, 63);
        let min = code(minima[group], dmin, 63);
        if group < 4 {
            output[4 + group] = scale;
            output[8 + group] = min;
        } else {
            output[4 + group - 4] |= (scale >> 4) << 6;
            output[4 + group] |= (min >> 4) << 6;
            output[8 + group] = (scale & 15) | ((min & 15) << 4);
        }
        let scale = d * f32::from(scale);
        let min = dmin * f32::from(min);
        for (lane, &value) in values.iter().enumerate() {
            let packed = code(value + min, scale, limit);
            nibble(
                &mut output[low + group / 2 * 32..],
                group % 2 * 32 + lane,
                32,
                packed,
            );
            if bits == 5 {
                output[16 + lane] |= (packed >> 4) << group;
            }
        }
    }
    Ok(())
}

/// Pick a nonnegative base and odd multipliers shared by the codebook groups.
pub(super) fn odd_base(scales: &[f32], max_code: u8, unit: f32) -> f32 {
    max_abs(scales) / ((2.0 * f32::from(max_code) + 1.0) * unit)
}

pub(super) fn odd_code(scale: f32, base: f32, max_code: u8, unit: f32) -> u8 {
    ((ratio(scale, base * unit) - 1.0) * 0.5)
        .round()
        .clamp(0.0, f32::from(max_code)) as u8
}

/// Search a positive codebook and encode the signs separately. For formats
/// with implicit sign parity, consider a single flipped sign per grid entry.
pub(super) fn signed_grid<const N: usize, W: Copy>(
    values: &[f32],
    grid: &[W],
    bytes: impl Fn(W) -> [u8; N],
    scale: f32,
    parity: bool,
) -> (usize, u8) {
    let signs = values.iter().enumerate().fold(0u8, |bits, (lane, value)| {
        bits | (u8::from(value.is_sign_negative()) << lane)
    });
    let needs_flip = parity && signs.count_ones() % 2 != 0;
    // Normalizing the input keeps a finite error even for large values.
    let normalization = max_abs(values).max(scale).max(f32::MIN_POSITIVE);
    let scale = scale / normalization;
    let values: [f32; N] = std::array::from_fn(|lane| values[lane].abs() / normalization);
    let mut best = (f32::INFINITY, 0, signs);
    for (index, &entry) in grid.iter().enumerate() {
        let mut error = 0.0;
        let mut cheapest_flip = (f32::INFINITY, 0);
        for (lane, byte) in bytes(entry).into_iter().enumerate() {
            let decoded = f32::from(byte) * scale;
            let delta = values[lane] - decoded;
            error += delta * delta;
            if needs_flip {
                let penalty = 4.0 * values[lane] * decoded;
                if penalty < cheapest_flip.0 {
                    cheapest_flip = (penalty, lane);
                }
            }
        }
        let mut entry_signs = signs;
        if needs_flip {
            error += cheapest_flip.0;
            entry_signs ^= 1 << cheapest_flip.1;
        }
        if error < best.0 {
            best = (error, index, entry_signs);
        }
    }
    (best.1, best.2)
}

pub(super) fn iq1_grid(values: &[f32], scale: f32, delta: f32) -> (f32, usize) {
    let normalization = max_abs(values).max(scale).max(f32::MIN_POSITIVE);
    let scale = scale / normalization;
    let values: [f32; 8] = std::array::from_fn(|lane| values[lane] / normalization);
    let mut best = (f32::INFINITY, 0);
    for (index, entry) in crate::loader::iq1_grid::IQ1_GRID.iter().enumerate() {
        let grid = entry.to_le_bytes().map(|byte| f32::from(byte as i8));
        let error = values
            .iter()
            .zip(grid)
            .map(|(&value, code)| {
                let error = value - scale * (code + delta);
                error * error
            })
            .sum::<f32>();
        if error < best.0 {
            best = (error, index);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::loader::decode_tensor;
    use burn::tensor::{DType, Shape, quantization::QuantizedBytes};

    fn round_trip<Q: GgufFormat>() {
        let (elements, bytes) = Q::BLOCK_LAYOUT;
        assert_eq!(Q::GGML_TYPE.block_layout(), Some((elements, bytes)));
        let values: Vec<_> = (0..elements)
            .map(|i| (i as f32 * 0.73).cos() * (1.0 + (i / 16) as f32 * 0.2))
            .collect();
        let mut output = vec![0xff; bytes];
        Q::quantize(&values, &mut output).unwrap();
        let data = decode_tensor(&output, Shape::new([elements]), Q::GGML_TYPE).unwrap();
        let decoded: Vec<f32> = match data.dtype() {
            DType::QFloat(scheme) => {
                let (values, scales) = QuantizedBytes {
                    bytes: data.bytes().clone(),
                    scheme,
                    shape: data.shape().clone(),
                }
                .into_vec_i8();
                values
                    .into_iter()
                    .map(|v| f32::from(v) * scales.block[0])
                    .collect()
            }
            _ => data.convert::<f32>().try_to_vec().unwrap(),
        };
        let energy: f32 = values.iter().map(|v| v * v).sum();
        let error: f32 = decoded
            .iter()
            .zip(&values)
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        assert!(
            error < 0.65 * energy,
            "{} decoded with relative error {}",
            Q::GGML_TYPE,
            error / energy
        );
        assert!(Q::quantize(&values[1..], &mut output).is_err());
        assert!(Q::quantize(&values, &mut output[1..]).is_err());
    }

    #[test]
    fn packed_encoders_round_trip_through_the_loader() {
        round_trip::<Q1_0>();
        round_trip::<Q2_0>();
        round_trip::<Q2_K>();
        round_trip::<Q3_K>();
        round_trip::<Q4_0>();
        round_trip::<Q4_1>();
        round_trip::<Q4_K>();
        round_trip::<Q5_0>();
        round_trip::<Q5_1>();
        round_trip::<Q5_K>();
        round_trip::<Q6_K>();
        round_trip::<Q8_0>();
        round_trip::<Q8_1>();
        round_trip::<Q8_K>();
        round_trip::<IQ1_S>();
        round_trip::<IQ1_M>();
        round_trip::<IQ2_XXS>();
        round_trip::<IQ2_XS>();
        round_trip::<IQ2_S>();
        round_trip::<IQ3_XXS>();
        round_trip::<IQ3_S>();
        round_trip::<IQ4_NL>();
        round_trip::<IQ4_XS>();
        round_trip::<TQ1_0>();
        round_trip::<TQ2_0>();
        round_trip::<MXFP4>();
        round_trip::<NVFP4>();
        round_trip::<F8_E4M3>();
        round_trip::<F16>();
        round_trip::<BF16>();
        round_trip::<F32>();
        round_trip::<F64>();
        round_trip::<I8>();
        round_trip::<I16>();
        round_trip::<I32>();
        round_trip::<I64>();
    }
}
