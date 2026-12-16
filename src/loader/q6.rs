use burn::tensor::{Shape, TensorData};
use half::f16;

use crate::error::EngineError;

pub(super) fn q6_k_to_f32_tensordata(
    bytes: &[u8],
    shape: Shape,
) -> Result<TensorData, EngineError> {
    let numel = super::validate_quantized_bytes(bytes, &shape, 256, 210)?;
    let mut out = vec![0.0; numel];
    for (block, values) in bytes.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
        let d = f16::from_le_bytes([block[208], block[209]]).to_f32();
        let low = &block[..128];
        let high = &block[128..192];
        let scales = &block[192..208];
        for half in 0..2 {
            for lane in 0..32 {
                for group in 0..4 {
                    let packed = low[half * 64 + (group % 2) * 32 + lane];
                    let low4 = (packed >> (4 * (group / 2))) & 15;
                    let high2 = (high[half * 32 + lane] >> (2 * group)) & 3;
                    let code = ((low4 | (high2 << 4)) as i32) - 32;
                    let scale = scales[half * 8 + group * 2 + lane / 16] as i8;
                    values[half * 128 + group * 32 + lane] = d * scale as f32 * code as f32;
                }
            }
        }
    }
    Ok(TensorData::new(out, shape))
}
