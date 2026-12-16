use super::{GGMLType, GgufFormat};
use super::{
    bytes::{byte, nibble},
    f8::e4m3_magnitude,
    mxfp4::e2m1_units,
};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `NVFP4` layout.
pub struct NVFP4;

impl GgufFormat for NVFP4 {
    const GGML_TYPE: GGMLType = GGMLType::NVFP4;
}

#[cube]
impl QuantFormat for NVFP4 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 64 * 36;
        let group = (index % 64) / 16;
        let exponent = byte(raw, block + group);
        let scale = if exponent == 0 || exponent == 127 {
            0.0f32
        } else {
            e4m3_magnitude(exponent & 127) * 0.5f32
        };
        let code = nibble(raw, block + 4 + 8 * group, index % 16, 8);
        T::cast_from(scale * e2m1_units(code))
    }
}
