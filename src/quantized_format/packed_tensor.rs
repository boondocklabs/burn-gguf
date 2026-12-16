use super::QuantFormat;
use cubecl::prelude::*;
use std::marker::PhantomData;

/// A GPU view of packed bytes whose format is known at kernel specialization.
#[derive(CubeType, CubeLaunch)]
pub struct PackedTensor<Q: QuantFormat> {
    raw: &'static Tensor<u8>,
    tables: ComptimeOption<&'static Tensor<u32>>,
    #[cube(comptime)]
    format: PhantomData<Q>,
}

impl<Q: QuantFormat> PackedTensor<Q> {
    /// Bind the bytes for `Q` and any lookup table that the layout requires.
    pub fn from_bindings(raw: TensorArg, tables: Option<TensorArg>) -> PackedTensorLaunch<Q> {
        PackedTensorLaunch::new(raw, tables.into(), PhantomData)
    }
}

#[cube]
impl<Q: QuantFormat> PackedTensor<Q> {
    /// Decode one logical element using the format of this tensor.
    pub fn dequantize<T: Float>(&self, index: usize) -> T {
        Q::dequantize::<T>(self.raw, self.tables, index)
    }

    /// Decode `start..start + out.len()` using this tensor's format and tables.
    pub fn dequantize_range<T: Float>(&self, start: usize, out: &mut [T]) {
        Q::dequantize_range::<T>(self.raw, self.tables, start, out);
    }

    /// Decode a fixed-size range into a CubeCL vector.
    pub fn dequantize_range_comptime<T: Float, const N: usize>(
        &self,
        start: usize,
    ) -> Vector<T, Const<N>> {
        Q::dequantize_range_comptime::<T, N>(self.raw, self.tables, start)
    }
}
