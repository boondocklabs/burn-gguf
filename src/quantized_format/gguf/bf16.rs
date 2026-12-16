use super::{GGMLType, GgufFormat, bytes::read_u16_le};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `BF16` layout.
pub struct BF16;

impl GgufFormat for BF16 {
    const GGML_TYPE: GGMLType = GGMLType::BF16;
}

#[cube]
impl QuantDecode for BF16 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let bits = u32::cast_from(read_u16_le(raw, index * 2)) << 16;
        T::cast_from(f32::reinterpret(bits))
    }
}

impl QuantFormat for BF16 {
    const BLOCK_LAYOUT: (usize, usize) = (1, 2);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<1, 2>(values, output)?;
        let value = half::bf16::from_f32(values[0]);
        anyhow::ensure!(value.is_finite(), "unrepresentable BF16 value");
        *output = value.to_le_bytes();
        Ok(())
    }
}
