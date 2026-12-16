use super::bytes::byte;
use super::bytes::nibble;
use super::bytes::read_f16_le;
use super::{
    GGMLType, GgufFormat,
    k_quants::{read_group_nibble, read_scale_min},
};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `Q5_0` layout.
pub struct Q5_0;

impl GgufFormat for Q5_0 {
    const GGML_TYPE: GGMLType = GGMLType::Q5_0;
}

/// Type marker for the GGUF `Q5_1` layout.
pub struct Q5_1;

impl GgufFormat for Q5_1 {
    const GGML_TYPE: GGMLType = GGMLType::Q5_1;
}

/// Type marker for the GGUF `Q5_K` layout.
pub struct Q5_K;

impl GgufFormat for Q5_K {
    const GGML_TYPE: GGMLType = GGMLType::Q5_K;
}

#[cube]
impl QuantDecode for Q5_K {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = (index / 256) * 176;
        let group = (index % 256) / 32;
        let lane = index % 32;

        // The fifth-bit plane sits between the 16-byte header and the
        // low nibbles. Each byte stores one lane's high bits across eight groups.
        let high_bits = u32::cast_from(raw[block + 16 + lane]);
        let high_bit = (high_bits >> u32::cast_from(group)) & 1;
        let low = read_group_nibble(raw, block + 48, group, lane);
        let code = low | (high_bit << 4);
        let (scale, min) = read_scale_min(raw, block, group);
        T::cast_from(scale * f32::cast_from(code) - min)
    }
}

#[cube]
impl QuantDecode for Q5_0 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 32 * 22;
        let lane = index % 32;
        let code = nibble(raw, block + 6, lane, 16);
        let high = (byte(raw, block + 2 + lane / 8) >> (lane % 8)) & 1;
        let code = code | (high << 4);
        let scale = read_f16_le(raw, block);
        T::cast_from(scale * (f32::cast_from(code) - 16.0f32))
    }
}

#[cube]
impl QuantDecode for Q5_1 {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 32 * 24;
        let lane = index % 32;
        let code = nibble(raw, block + 8, lane, 16);
        let high = (byte(raw, block + 4 + lane / 8) >> (lane % 8)) & 1;
        let code = code | (high << 4);
        let scale = read_f16_le(raw, block);
        T::cast_from(scale * f32::cast_from(code) + read_f16_le(raw, block + 2))
    }
}

impl QuantFormat for Q5_0 {
    const BLOCK_LAYOUT: (usize, usize) = (32, 22);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<32, 22>(values, output)?;
        super::encode::pack_q4_q5(values, output, 5, false)?;
        Ok(())
    }
}

impl QuantFormat for Q5_1 {
    const BLOCK_LAYOUT: (usize, usize) = (32, 24);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<32, 24>(values, output)?;
        super::encode::pack_q4_q5(values, output, 5, true)?;
        Ok(())
    }
}

impl QuantFormat for Q5_K {
    const BLOCK_LAYOUT: (usize, usize) = (256, 176);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<256, 176>(values, output)?;
        super::encode::pack_k_affine(values, output, 5)?;
        Ok(())
    }
}
