use super::bytes::read_u16_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `I16` layout.
pub struct I16;

impl GgufFormat for I16 {
    const GGML_TYPE: GGMLType = GGMLType::I16;
}

#[cube]
impl QuantDecode for I16 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        T::cast_from(f32::cast_from(i16::reinterpret(read_u16_le(
            raw,
            index * 2,
        ))))
    }
}

impl QuantFormat for I16 {
    const BLOCK_LAYOUT: (usize, usize) = (1, 2);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<1, 2>(values, output)?;
        *output = (values[0] as i16).to_le_bytes();
        Ok(())
    }
}
