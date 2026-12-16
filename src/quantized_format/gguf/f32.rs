use super::{GGMLType, GgufFormat, bytes::read_u32_le};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `F32` layout.
pub struct F32;

impl GgufFormat for F32 {
    const GGML_TYPE: GGMLType = GGMLType::F32;
}

#[cube]
impl QuantDecode for F32 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        T::cast_from(f32::reinterpret(read_u32_le(raw, index * 4)))
    }
}

/// The GGUF F32 layout with a contiguous, four-byte-aligned binding.
pub(crate) struct AlignedF32;

#[cube]
impl QuantDecode for AlignedF32 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let bytes = raw
            .as_slice()
            .as_vectorized()
            .with_vector_size::<Const<4>>();
        T::cast_from(f32::reinterpret(u32::reinterpret(bytes[index])))
    }
}

impl QuantFormat for F32 {
    const BLOCK_LAYOUT: (usize, usize) = (1, 4);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<1, 4>(values, output)?;
        *output = (values[0]).to_le_bytes();
        Ok(())
    }
}

impl QuantFormat for AlignedF32 {
    const BLOCK_LAYOUT: (usize, usize) = F32::BLOCK_LAYOUT;

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        F32::quantize(values, output)
    }
}
