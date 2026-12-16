use super::bytes::byte;
use super::bytes::read_f16_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `Q1_0` layout.
pub struct Q1_0;

impl GgufFormat for Q1_0 {
    const GGML_TYPE: GGMLType = GGMLType::Q1_0;
}

#[cube]
impl QuantDecode for Q1_0 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 128 * 18;
        let lane = index % 128;
        let scale = read_f16_le(raw, block);
        let bit = (byte(raw, block + 2 + lane / 8) >> (lane % 8)) & 1;
        T::cast_from(select(bit == 0, -scale, scale))
    }
}

impl QuantFormat for Q1_0 {
    const BLOCK_LAYOUT: (usize, usize) = (128, 18);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<128, 18>(values, output)?;
        let mean = values.iter().map(|x| x.abs()).sum::<f32>() / 128.0;
        super::encode::store_half(output, 0, mean)?;
        output[2..].fill(0);
        for (lane, &value) in values.iter().enumerate() {
            output[2 + lane / 8] |= u8::from(value >= 0.0) << (lane % 8);
        }
        Ok(())
    }
}
