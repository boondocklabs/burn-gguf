use super::{GGMLType, GgufFormat, bytes::read_f16_le};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `F16` layout.
pub struct F16;

impl GgufFormat for F16 {
    const GGML_TYPE: GGMLType = GGMLType::F16;
}

#[cube]
impl QuantDecode for F16 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        T::cast_from(read_f16_le(raw, index * 2))
    }
}

impl QuantFormat for F16 {
    const BLOCK_LAYOUT: (usize, usize) = (1, 2);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<1, 2>(values, output)?;
        let value = half::f16::from_f32(values[0]);
        anyhow::ensure!(value.is_finite(), "unrepresentable F16 value");
        *output = value.to_le_bytes();
        Ok(())
    }
}
