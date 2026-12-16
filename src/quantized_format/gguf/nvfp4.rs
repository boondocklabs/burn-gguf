use super::{GGMLType, GgufFormat};
use super::{
    bytes::{byte, nibble},
    f8::e4m3_magnitude,
    mxfp4::e2m1_units,
};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `NVFP4` layout.
pub struct NVFP4;

impl GgufFormat for NVFP4 {
    const GGML_TYPE: GGMLType = GGMLType::NVFP4;
}

#[cube]
impl QuantDecode for NVFP4 {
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

impl QuantFormat for NVFP4 {
    const BLOCK_LAYOUT: (usize, usize) = (64, 36);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<64, 36>(values, output)?;
        use super::encode::{e4m3_code, e4m3_value, max_abs, pack_e2m1};
        for (group, values) in values.chunks_exact(16).enumerate() {
            let code = e4m3_code(max_abs(values) / 6.0);
            output[group] = code;
            let start = 4 + group * 8;
            pack_e2m1(
                values,
                &mut output[start..start + 8],
                e4m3_value(code) * 0.5,
            );
        }
        Ok(())
    }
}
