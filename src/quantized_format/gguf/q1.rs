use super::bytes::byte;
use super::bytes::read_f16_le;
use super::{GGMLType, GgufFormat};
use crate::quantized_format::QuantFormat;
use cubecl::prelude::*;

/// Type marker for the GGUF `Q1_0` layout.
pub struct Q1_0;

impl GgufFormat for Q1_0 {
    const GGML_TYPE: GGMLType = GGMLType::Q1_0;
}

#[cube]
impl QuantFormat for Q1_0 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 128 * 18;
        let lane = index % 128;
        let scale = read_f16_le(raw, block);
        let bit = (byte(raw, block + 2 + lane / 8) >> (lane % 8)) & 1;
        T::cast_from(select(bit == 0, -scale, scale))
    }
}
