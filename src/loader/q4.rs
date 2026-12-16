use burn::tensor::TensorData;
use half::f16;

use crate::error::EngineError;

const QK_K: usize = 256;
const Q4_K_SCALE_BYTES: usize = 12;
const Q4_K_QS_BYTES: usize = 128;
const Q4_K_BLOCK_BYTES: usize = 2 + 2 + Q4_K_SCALE_BYTES + Q4_K_QS_BYTES;

pub fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 0x3f, scales[j + 4] & 0x3f)
    } else {
        let scale = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4);
        let min = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (scale, min)
    }
}

pub fn q4_k_to_f32_tensordata(
    bytes: &[u8],
    shape: burn::tensor::Shape,
) -> Result<TensorData, EngineError> {
    let numel = super::validate_quantized_bytes(bytes, &shape, QK_K, Q4_K_BLOCK_BYTES)?;

    let mut out = Vec::<f32>::with_capacity(numel);

    for block in bytes.chunks_exact(Q4_K_BLOCK_BYTES) {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let dmin = f16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();

        let scales = &block[4..16];
        let qs = &block[16..];

        for group in 0..8 {
            let (sc, m) = get_scale_min_k4(group, scales);
            let scale = d * sc as f32;
            let min = dmin * m as f32;

            for j in 0..32 {
                // Each 32-byte stripe holds two consecutive groups: low then high nibbles.
                let qbyte = qs[(group / 2) * 32 + j];
                let q = if group % 2 == 0 {
                    qbyte & 0x0f
                } else {
                    qbyte >> 4
                };

                out.push(scale * q as f32 - min);
            }
        }
    }

    Ok(TensorData::new(out, shape))
}
