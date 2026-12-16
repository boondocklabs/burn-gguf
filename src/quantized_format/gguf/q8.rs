use super::bytes::read_u32_le;
use super::{GGMLType, GgufFormat, bytes::read_f16_le};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `Q8_0` layout.
pub struct Q8_0;

impl GgufFormat for Q8_0 {
    const GGML_TYPE: GGMLType = GGMLType::Q8_0;
}

#[cube]
impl QuantFormat for Q8_0 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 32 * 34;
        let code = f32::cast_from(i8::reinterpret(raw[block + 2 + index % 32]));
        T::cast_from(read_f16_le(raw, block) * code)
    }
}

/// Type marker for the GGUF `Q8_1` layout.
pub struct Q8_1;

impl GgufFormat for Q8_1 {
    const GGML_TYPE: GGMLType = GGMLType::Q8_1;
}

/// Type marker for the GGUF `Q8_K` layout.
pub struct Q8_K;

impl GgufFormat for Q8_K {
    const GGML_TYPE: GGMLType = GGMLType::Q8_K;
}

#[cube]
impl QuantFormat for Q8_1 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 32 * 36;
        let code = f32::cast_from(i8::reinterpret(raw[block + 4 + index % 32]));
        T::cast_from(read_f16_le(raw, block) * code)
    }
}

#[cube]
impl QuantFormat for Q8_K {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 256 * 292;
        let scale = f32::reinterpret(read_u32_le(raw, block));
        let code = f32::cast_from(i8::reinterpret(raw[block + 4 + index % 256]));
        T::cast_from(scale * code)
    }
}
