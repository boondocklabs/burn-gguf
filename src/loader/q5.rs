use burn::tensor::TensorData;

use crate::{error::EngineError, loader::q4::get_scale_min_k4};
use half::f16;

const Q5_K_BLOCK_BYTES: usize = 2 + 2 + 12 + 32 + 128; // d + dmin + scales + qh + qs = 176

#[inline]
fn read_f16_le(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

pub fn q5_k_to_f32_tensordata(
    bytes: &[u8],
    shape: burn::tensor::Shape,
) -> Result<TensorData, EngineError> {
    let numel = super::validate_quantized_bytes(bytes, &shape, 256, Q5_K_BLOCK_BYTES)?;

    let mut out = Vec::<f32>::with_capacity(numel);

    for block in bytes.chunks_exact(Q5_K_BLOCK_BYTES) {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);

        let scales = &block[4..16];
        let qh = &block[16..48]; // high bit mask, 256 bits
        let qs = &block[48..176]; // low 4 bits packed

        for group in 0..8 {
            let (sc, m) = get_scale_min_k4(group, scales);
            let scale = d * sc as f32;
            let min = dmin * m as f32;

            for j in 0..32 {
                let low_byte = qs[(group / 2) * 32 + j];
                let low4 = if group % 2 == 0 {
                    low_byte & 0x0f
                } else {
                    low_byte >> 4
                };

                // Each qh byte holds the high bits for position j in all eight groups.
                let high_bit = (qh[j] >> group) & 1;
                let q = low4 | (high_bit << 4);

                out.push(scale * q as f32 - min);
            }
        }
    }

    Ok(TensorData::new(out, shape))
}
