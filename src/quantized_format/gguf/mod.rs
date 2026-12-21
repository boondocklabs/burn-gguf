//! Device decoders for the supported on-disk GGUF tensor layouts.

// Keep marker names identical to the GGUF tensor types.
#![allow(non_camel_case_types)]

use super::QuantFormat;
pub use gguf_rs::GGMLType;

/// Maps a marker type to its wire type. Use [`GGMLType::block_layout`] for
/// the number of elements and bytes in a block.
pub trait GgufFormat: QuantFormat {
    const GGML_TYPE: GGMLType;
}

mod bf16;
pub(crate) mod block_dot;
mod bytes;
mod decode;
mod encode;
mod f16;
mod f32;
mod f64;
mod f8;
mod i16;
mod i32;
mod i64;
mod i8;
mod iq1;
mod iq2;
mod iq3;
pub(crate) mod iq4;
mod k_quants;
mod mxfp4;
mod nvfp4;
mod q1;
mod q2;
mod q3;
mod q4;
mod q5;
mod q6;
mod q8;
pub(crate) mod tables;
pub use tables::packed_iq_codebooks;
mod tq1;
mod tq2;

#[cfg(all(
    test,
    any(feature = "cuda", all(feature = "metal", target_os = "macos"))
))]
mod tests;

pub use bf16::BF16;
pub(crate) use decode::{decode_aligned_quartet, dequantize_f32};
pub use encode::quantize_bf16_rows;
pub use f8::F8_E4M3;
pub use f16::F16;
pub(crate) use f32::AlignedF32;
pub use f32::F32;
pub use f64::F64;
pub use i8::I8;
pub use i16::I16;
pub use i32::I32;
pub use i64::I64;
pub use iq1::{IQ1_M, IQ1_S};
pub use iq2::{IQ2_S, IQ2_XS, IQ2_XXS};
pub use iq3::{IQ3_S, IQ3_XXS};
pub use iq4::{IQ4_NL, IQ4_XS};
pub use mxfp4::MXFP4;
pub use nvfp4::NVFP4;
pub use q1::Q1_0;
pub use q2::{Q2_0, Q2_K};
pub use q3::Q3_K;
pub(crate) use q4::{InterleavedQ4, read_pair_aligned as read_q4_k_pair_aligned};
pub use q4::{Q4_0, Q4_1, Q4_K};
pub use q5::{Q5_0, Q5_1, Q5_K};
pub use q6::Q6_K;
pub(crate) use q6::{
    Q6_K_PAIR_ALIGNED_ID, Q6_K_PAIR_BYTES, Q6_KPairAligned, align_q6_k_pairs, restore_q6_k_pairs,
};
pub use q8::{Q8_0, Q8_1, Q8_K};
pub use tq1::TQ1_0;
pub use tq2::TQ2_0;
