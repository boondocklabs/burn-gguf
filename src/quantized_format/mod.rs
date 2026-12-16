//! Host encoding and device decoding contracts for packed quantized weights.

pub mod gguf;
mod packed_tensor;

pub use packed_tensor::{PackedTensor, PackedTensorLaunch};

use cubecl::prelude::*;

/// A packed layout with a host encoder and device decoder.
///
/// Kernel code chooses the decode type independently of its accumulator type.
/// Device-specific repacks can implement this trait as well as on-disk formats.
pub trait QuantFormat: 'static + Send + Sync + QuantFormatRange + QuantDecode {
    /// Number of input values and output bytes for one block.
    const BLOCK_LAYOUT: (usize, usize);

    /// Encode exactly one block of finite FP32 values into little-endian bytes.
    /// Use the format's block layout to size both slices.
    fn quantize(values: &[f32], output: &mut [u8]) -> anyhow::Result<()>;
}

/// Scalar device decoding, expanded independently of the Rust host encoder.
#[cube]
pub trait QuantDecode {
    /// Decode the value at a logical element index in the packed tensor.
    ///
    /// `raw` contains packed bytes. Pass `Some` with the lookup data for
    /// codebook formats, and `None` for formats that decode from bytes alone.
    fn dequantize<T: Float>(
        raw: &Tensor<u8>,
        tables: ComptimeOption<&Tensor<u32>>,
        index: usize,
    ) -> T;
}

/// Range decoding shared by all [`QuantFormat`] implementations.
#[cube]
pub trait QuantFormatRange {
    /// Decode `start..start + out.len()` into a tensor or shared-memory slice.
    /// The caller assigns disjoint output slices to kernel units and keeps each
    /// range within the logical length of the packed input.
    fn dequantize_range<T: Float>(
        raw: &Tensor<u8>,
        tables: ComptimeOption<&Tensor<u32>>,
        start: usize,
        out: &mut [T],
    );

    /// Decode `N` consecutive values into a fixed-size vector. The aligned
    /// path decodes groups of four and unrolls all writes to constant lanes.
    fn dequantize_range_comptime<T: Float, const N: usize>(
        raw: &Tensor<u8>,
        tables: ComptimeOption<&Tensor<u32>>,
        start: usize,
    ) -> Vector<T, Const<N>>;
}

// CubeCL does not expand default trait bodies. Use a blanket implementation
// to share the range loop across all formats.
#[cube]
impl<Q: QuantFormat> QuantFormatRange for Q {
    fn dequantize_range<T: Float>(
        raw: &Tensor<u8>,
        tables: ComptimeOption<&Tensor<u32>>,
        start: usize,
        out: &mut [T],
    ) {
        let len = out.len();
        let head = ((4 - start % 4) % 4).min(len);
        let groups = (len - head) / 4;
        let end = head + groups * 4;
        for offset in 0..head {
            out[offset] = Q::dequantize::<T>(raw, tables, start + offset);
        }
        for group in 0..groups {
            let offset = head + group * 4;
            let decoded = gguf::decode_aligned_quartet::<Q, T>(raw, tables, start + offset);
            #[unroll]
            for lane in 0usize..4 {
                out[offset + lane] = decoded.extract(lane);
            }
        }
        for offset in end..len {
            out[offset] = Q::dequantize::<T>(raw, tables, start + offset);
        }
    }

    fn dequantize_range_comptime<T: Float, const N: usize>(
        raw: &Tensor<u8>,
        tables: ComptimeOption<&Tensor<u32>>,
        start: usize,
    ) -> Vector<T, Const<N>> {
        let mut output = Vector::<T, Const<N>>::empty();
        if comptime!(N >= 4) && start % 4 == 0 {
            if comptime!(N == 4) {
                let decoded = gguf::decode_aligned_quartet::<Q, T>(raw, tables, start);
                return Vector::<T, Const<N>>::reinterpret(decoded);
            }
            #[unroll]
            for group in 0..comptime!(N / 4) {
                let decoded = gguf::decode_aligned_quartet::<Q, T>(raw, tables, start + group * 4);
                #[unroll]
                for lane in 0usize..4 {
                    output.insert(group * 4 + lane, decoded.extract(lane));
                }
            }
            #[unroll]
            for lane in comptime!(N / 4 * 4)..comptime!(N) {
                output.insert(lane, Q::dequantize::<T>(raw, tables, start + lane));
            }
        } else {
            #[unroll]
            for lane in 0..comptime!(N) {
                output.insert(lane, Q::dequantize::<T>(raw, tables, start + lane));
            }
        }
        output
    }
}
