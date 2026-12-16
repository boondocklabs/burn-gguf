//! Specialize a GGUF decoder when the file supplied the format ID.
use super::*;
use crate::quantized_format::{QuantDecode, QuantFormat};
use cubecl::prelude::*;

#[cube]
pub(crate) fn dequantize_f32(
    raw: &Tensor<u8>,
    tables: ComptimeOption<&Tensor<u32>>,
    i: usize,
    #[comptime] format: u32,
) -> f32 {
    if comptime!(format == F32::GGML_TYPE as u32) {
        return F32::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == F16::GGML_TYPE as u32) {
        return F16::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q8_0::GGML_TYPE as u32) {
        return Q8_0::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q4_K::GGML_TYPE as u32) {
        return Q4_K::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q5_K::GGML_TYPE as u32) {
        return Q5_K::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q6_K::GGML_TYPE as u32) {
        return Q6_K::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q6_K_PAIR_ALIGNED_ID) {
        return Q6_KPairAligned::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == IQ4_XS::GGML_TYPE as u32) {
        return IQ4_XS::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q4_0::GGML_TYPE as u32) {
        return Q4_0::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q4_1::GGML_TYPE as u32) {
        return Q4_1::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q5_0::GGML_TYPE as u32) {
        return Q5_0::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q5_1::GGML_TYPE as u32) {
        return Q5_1::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q8_1::GGML_TYPE as u32) {
        return Q8_1::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q2_K::GGML_TYPE as u32) {
        return Q2_K::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q3_K::GGML_TYPE as u32) {
        return Q3_K::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q8_K::GGML_TYPE as u32) {
        return Q8_K::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == IQ4_NL::GGML_TYPE as u32) {
        return IQ4_NL::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == I8::GGML_TYPE as u32) {
        return I8::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == I16::GGML_TYPE as u32) {
        return I16::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == I32::GGML_TYPE as u32) {
        return I32::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == I64::GGML_TYPE as u32) {
        return I64::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == F64::GGML_TYPE as u32) {
        return F64::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == BF16::GGML_TYPE as u32) {
        return BF16::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == TQ1_0::GGML_TYPE as u32) {
        return TQ1_0::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == TQ2_0::GGML_TYPE as u32) {
        return TQ2_0::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == MXFP4::GGML_TYPE as u32) {
        return MXFP4::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == NVFP4::GGML_TYPE as u32) {
        return NVFP4::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q1_0::GGML_TYPE as u32) {
        return Q1_0::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == Q2_0::GGML_TYPE as u32) {
        return Q2_0::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == F8_E4M3::GGML_TYPE as u32) {
        return F8_E4M3::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == IQ2_XXS::GGML_TYPE as u32) {
        return IQ2_XXS::dequantize::<f32>(raw, tables, i);
    }
    if comptime!(format == IQ2_XS::GGML_TYPE as u32) {
        return IQ2_XS::dequantize::<f32>(raw, tables, i);
    }
    if comptime!(format == IQ3_XXS::GGML_TYPE as u32) {
        return IQ3_XXS::dequantize::<f32>(raw, tables, i);
    }
    if comptime!(format == IQ1_S::GGML_TYPE as u32) {
        return IQ1_S::dequantize::<f32>(raw, tables, i);
    }
    if comptime!(format == IQ3_S::GGML_TYPE as u32) {
        return IQ3_S::dequantize::<f32>(raw, tables, i);
    }
    if comptime!(format == IQ2_S::GGML_TYPE as u32) {
        return IQ2_S::dequantize::<f32>(raw, tables, i);
    }
    if comptime!(format == IQ1_M::GGML_TYPE as u32) {
        return IQ1_M::dequantize::<f32>(raw, tables, i);
    }
    f32::NAN.runtime()
}

#[cube]
pub(crate) fn decode_aligned_quartet<Q: QuantFormat, T: Float>(
    raw: &Tensor<u8>,
    tables: ComptimeOption<&Tensor<u32>>,
    index: usize,
) -> Vector<T, Const<4>> {
    if comptime!(std::any::TypeId::of::<Q>() == std::any::TypeId::of::<Q4_K>()) {
        return super::q4::decode_quartet::<T>(raw, index);
    }
    if comptime!(std::any::TypeId::of::<Q>() == std::any::TypeId::of::<Q6_K>()) {
        return super::q6::decode_quartet::<T>(raw, index, false);
    }
    if comptime!(std::any::TypeId::of::<Q>() == std::any::TypeId::of::<Q6_KPairAligned>()) {
        return super::q6::decode_quartet::<T>(raw, index, true);
    }
    if comptime!(std::any::TypeId::of::<Q>() == std::any::TypeId::of::<IQ2_XS>()) {
        return super::iq2::decode_xs_quartet::<T>(raw, tables.unwrap(), index);
    }
    if comptime!(std::any::TypeId::of::<Q>() == std::any::TypeId::of::<IQ3_XXS>()) {
        return super::iq3::decode_xxs_quartet::<T>(raw, tables.unwrap(), index);
    }
    let mut values = Vector::<T, Const<4>>::empty();
    #[unroll]
    for i in 0usize..4 {
        values.insert(i, Q::dequantize::<T>(raw, tables, index + i));
    }
    values
}
