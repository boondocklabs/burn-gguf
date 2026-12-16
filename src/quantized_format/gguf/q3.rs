use super::bytes::byte;
use super::bytes::read_f16_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `Q3_K` layout.
pub struct Q3_K;

impl GgufFormat for Q3_K {
    const GGML_TYPE: GGMLType = GGMLType::Q3_K;
}

#[cube]
impl QuantDecode for Q3_K {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 256 * 110;
        let lane = index % 256;
        let group = lane / 16;
        let offset = lane / 128 * 32 + lane % 32;
        let shift = 2 * ((lane % 128) / 32);
        let code = (byte(raw, block + 32 + offset) >> shift) & 3;
        let high = (byte(raw, block + lane % 32) >> (lane / 32)) & 1;
        let lo = (byte(raw, block + 96 + group % 8) >> (4 * (group / 8))) & 15;
        let hi = (byte(raw, block + 104 + group % 4) >> (2 * (group / 4))) & 3;
        let scale = f32::cast_from(lo | (hi << 4)) - 32.0f32;
        let value = f32::cast_from(code) - 4.0f32 * f32::cast_from(high ^ 1);
        T::cast_from((read_f16_le(raw, block + 108) * scale) * value)
    }
}

impl QuantFormat for Q3_K {
    const BLOCK_LAYOUT: (usize, usize) = (256, 110);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<256, 110>(values, output)?;
        use super::encode::{code, max_abs, ratio, store_half};
        let scales: [f32; 16] =
            std::array::from_fn(|group| max_abs(&values[16 * group..16 * (group + 1)]) / 3.0);
        output.fill(0);
        let base = store_half(output, 108, max_abs(&scales) / 31.0)?;
        for (group, &scale) in scales.iter().enumerate() {
            let multiplier = code(scale, base, 31);
            let meta = multiplier + 32;
            output[96 + group % 8] |= (meta & 15) << (4 * (group / 8));
            output[104 + group % 4] |= (meta >> 4) << (2 * (group / 4));
            for lane in group * 16..(group + 1) * 16 {
                let value = ratio(values[lane], base * f32::from(multiplier));
                let code = (value.round().clamp(-4.0, 3.0) + 4.0) as u8;
                output[lane % 32] |= (code >> 2) << (lane / 32);
                let byte = 32 + (lane / 128) * 32 + lane % 32;
                output[byte] |= (code & 3) << (2 * ((lane % 128) / 32));
            }
        }
        Ok(())
    }
}
