use super::bytes::read_u32_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `I32` layout.
pub struct I32;

impl GgufFormat for I32 {
    const GGML_TYPE: GGMLType = GGMLType::I32;
}

#[cube]
impl QuantDecode for I32 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        T::cast_from(f32::cast_from(i32::reinterpret(read_u32_le(
            raw,
            index * 4,
        ))))
    }
}

impl QuantFormat for I32 {
    const BLOCK_LAYOUT: (usize, usize) = (1, 4);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<1, 4>(values, output)?;
        *output = (values[0] as i32).to_le_bytes();
        Ok(())
    }
}
