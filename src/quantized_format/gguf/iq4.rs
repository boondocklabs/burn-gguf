use super::bytes::nibble;
use super::bytes::{byte, read_f16_le, read_u16_le};
use super::{GGMLType, GgufFormat};
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

/// Type marker for the GGUF `IQ4_NL` layout.
pub struct IQ4_NL;

impl GgufFormat for IQ4_NL {
    const GGML_TYPE: GGMLType = GGMLType::IQ4_NL;
}

/// Type marker for the GGUF `IQ4_XS` layout.
pub struct IQ4_XS;

impl GgufFormat for IQ4_XS {
    const GGML_TYPE: GGMLType = GGMLType::IQ4_XS;
}

#[cube]
pub(crate) fn iq4_value(code: u32) -> f32 {
    // Four packed signed bytes per word: branchless lookup instead of sixteen
    // divergent control-flow paths for the nonlinear IQ4 levels.
    let lo = select(code < 4, 0xbfad9881u32, 0xf6eaddcfu32);
    let hi = select(code < 12, 0x26190d01u32, 0x71594535u32);
    let word = select(code < 8, lo, hi);
    f32::cast_from(i8::reinterpret(u8::cast_from(
        (word >> ((code % 4) * 8)) & 255,
    )))
}

#[cube]
impl QuantDecode for IQ4_NL {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 32 * 18;
        let code = nibble(raw, block + 2, index % 32, 16);
        T::cast_from(read_f16_le(raw, block) * iq4_value(u32::cast_from(code)))
    }
}

#[cube]
impl QuantDecode for IQ4_XS {
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        _tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T {
        let block = index / 256 * 136;
        let group = (index % 256) / 32;
        let lane = index % 32;
        let low = (byte(raw, block + 4 + group / 2) >> (4 * (group % 2))) & 15;
        let high = (usize::cast_from(read_u16_le(raw, block + 2)) >> (2 * group)) & 3;
        let scale = f32::cast_from(low | (high << 4)) - 32.0f32;
        let code = nibble(raw, block + 8 + 16 * group, lane, 16);
        T::cast_from((read_f16_le(raw, block) * scale) * iq4_value(u32::cast_from(code)))
    }
}

impl QuantFormat for IQ4_NL {
    const BLOCK_LAYOUT: (usize, usize) = (32, 18);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<32, 18>(values, output)?;
        let scale = super::encode::store_half(output, 0, super::encode::peak(values) / -127.0)?;
        pack_iq4(values, &mut output[2..], scale);
        Ok(())
    }
}

impl QuantFormat for IQ4_XS {
    const BLOCK_LAYOUT: (usize, usize) = (256, 136);

    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()> {
        let (values, output) = super::encode::block::<256, 136>(values, output)?;
        use super::encode::{code, max_abs, peak, store_half};
        let scales: [f32; 8] =
            std::array::from_fn(|group| peak(&values[group * 32..(group + 1) * 32]) / -127.0);
        output.fill(0);
        let base = store_half(output, 0, max_abs(&scales) / 31.0)?;
        let mut high = 0u16;
        for (group, values) in values.chunks_exact(32).enumerate() {
            let magnitude = code(scales[group].abs(), base, 31);
            let scale = if scales[group].is_sign_negative() {
                -(magnitude as i8)
            } else {
                magnitude as i8
            };
            let meta = (scale + 32) as u8;
            output[4 + group / 2] |= (meta & 15) << (4 * (group % 2));
            high |= u16::from(meta >> 4) << (2 * group);
            pack_iq4(
                values,
                &mut output[8 + 16 * group..24 + 16 * group],
                base * f32::from(scale),
            );
        }
        output[2..4].copy_from_slice(&high.to_le_bytes());
        Ok(())
    }
}

fn pack_iq4(values: &[f32], output: &mut [u8], scale: f32) {
    use super::encode::{nearest, nibble, ratio};
    let codes = crate::loader::iq_tables::KVALUES_IQ4NL.map(f32::from);
    output.fill(0);
    for (lane, &value) in values.iter().enumerate() {
        nibble(output, lane, 16, nearest(ratio(value, scale), &codes));
    }
}
