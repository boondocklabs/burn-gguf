use super::{GGMLType, GgufFormat};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `I8` layout.
pub struct I8;

impl GgufFormat for I8 {
    const GGML_TYPE: GGMLType = GGMLType::I8;
}

#[cube]
impl QuantDecode for I8 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        T::cast_from(f32::cast_from(i8::reinterpret(raw[index])))
    }
}

impl QuantFormat for I8 {
    const BLOCK_LAYOUT: (usize, usize) = (1, 1);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<1, 1>(values, output)?;
        *output = (values[0] as i8).to_le_bytes();
        Ok(())
    }
}
