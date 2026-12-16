use super::{GGMLType, GgufFormat, bytes::read_u32_le};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `F32` layout.
pub struct F32;

impl GgufFormat for F32 {
    const GGML_TYPE: GGMLType = GGMLType::F32;
}

#[cube]
impl QuantFormat for F32 {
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
impl QuantFormat for AlignedF32 {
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
