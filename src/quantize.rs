//! Encoders for packed GGUF weights.
use anyhow::{Result, ensure};
use half::{bf16, f16};

/// Encode row-major, little-endian BF16 matrix data as GGML Q1_0.
/// Each 128-weight block stores an FP16 mean absolute weight and 16 sign bytes.
pub fn q1_0_from_bf16(input: &[u8], columns: usize) -> Result<Vec<u8>> {
    ensure!(
        columns > 0 && columns.is_multiple_of(128),
        "Q1_0 rows must contain a multiple of 128 weights"
    );
    let row_bytes = columns
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("BF16 row size overflow"))?;
    ensure!(
        !input.is_empty() && input.len().is_multiple_of(row_bytes),
        "incomplete BF16 matrix"
    );
    let mut output = Vec::with_capacity(input.len() / 256 * 18);
    for block in input.chunks_exact(256) {
        let mut signs = [0u8; 16];
        let mut sum = 0.0f32;
        for (i, pair) in block.chunks_exact(2).enumerate() {
            let w = bf16::from_le_bytes([pair[0], pair[1]]).to_f32();
            sum += w.abs();
            signs[i / 8] |= u8::from(w >= 0.0) << (i % 8);
        }
        let scale = f16::from_f32(sum / 128.0);
        ensure!(
            scale.is_finite(),
            "non-finite or unrepresentable Q1_0 scale"
        );
        output.extend_from_slice(&scale.to_le_bytes());
        output.extend_from_slice(&signs);
    }
    Ok(output)
}

/// Encode 32-weight blocks in the GGML Q4_0 layout, with the first half
/// of each block in the low nibbles and the second half in the high nibbles.
pub fn q4_0_from_bf16(input: &[u8], columns: usize) -> Result<Vec<u8>> {
    ensure!(
        columns > 0 && columns.is_multiple_of(32),
        "invalid Q4_0 row width"
    );
    ensure!(
        !input.is_empty()
            && input.len().is_multiple_of(
                columns
                    .checked_mul(2)
                    .ok_or_else(|| anyhow::anyhow!("row size overflow"))?
            ),
        "incomplete BF16 matrix"
    );
    let mut output = Vec::with_capacity(input.len() / 64 * 18);
    for block in input.chunks_exact(64) {
        let mut values = [0f32; 32];
        let mut peak = 0f32;
        for (value, pair) in values.iter_mut().zip(block.chunks_exact(2)) {
            *value = bf16::from_le_bytes([pair[0], pair[1]]).to_f32();
            ensure!(value.is_finite(), "non-finite Q4_0 weight");
            if value.abs() > peak.abs() {
                peak = *value;
            }
        }
        let scale = peak / -8.0;
        let stored = f16::from_f32(scale);
        ensure!(stored.is_finite(), "unrepresentable Q4_0 scale");
        let inverse = if scale == 0.0 { 0.0 } else { scale.recip() };
        let code = |value: f32| ((value * inverse + 8.5) as u8).min(15);
        output.extend_from_slice(&stored.to_le_bytes());
        for i in 0..16 {
            output.push(code(values[i]) | (code(values[i + 16]) << 4));
        }
    }
    Ok(output)
}
