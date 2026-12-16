use super::bytes::byte;
use super::bytes::read_f16_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `TQ2_0` layout.
pub struct TQ2_0;

impl GgufFormat for TQ2_0 {
    const GGML_TYPE: GGMLType = GGMLType::TQ2_0;
}

#[cube]
impl QuantDecode for TQ2_0 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 256 * 66;
        let lane = index % 256;
        let offset = lane / 128 * 32 + lane % 32;
        let shift = 2 * ((lane % 128) / 32);
        let code = (byte(raw, block + offset) >> shift) & 3;
        T::cast_from((f32::cast_from(code) - 1.0f32) * read_f16_le(raw, block + 64))
    }
}

impl QuantFormat for TQ2_0 {
    const BLOCK_LAYOUT: (usize, usize) = (256, 66);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<256, 66>(values, output)?;
        use super::encode::{max_abs, ratio, store_half};
        output.fill(0);
        let scale = store_half(output, 64, max_abs(values))?;
        for (lane, &value) in values.iter().enumerate() {
            let code = (ratio(value, scale).round().clamp(-1.0, 1.0) + 1.0) as u8;
            output[lane / 128 * 32 + lane % 32] |= code << (2 * ((lane % 128) / 32));
        }
        Ok(())
    }
}
