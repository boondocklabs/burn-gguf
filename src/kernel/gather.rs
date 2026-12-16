use crate::quantized_format::{PackedTensor, QuantFormat};
use cubecl::prelude::*;

/// Gather packed weight rows for contiguous token IDs into contiguous FP32 output.
///
/// Launch one thread per output element. The packed table has shape [rows, columns]
/// and the output has one row per ID. Invalid IDs produce rows of NaNs.
#[cube(launch, launch_unchecked)]
pub fn embedding<Q: QuantFormat>(
    ids: &Tensor<i32>,
    packed: &PackedTensor<Q>,
    output: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
) {
    comptime!(assert!(columns > 0));
    let index = ABSOLUTE_POS as usize;
    if index < output.len() {
        let id = ids[index / columns];
        if id >= 0 && usize::cast_from(id) < rows {
            output[index] =
                packed.dequantize::<f32>(usize::cast_from(id) * columns + index % columns);
        } else {
            output[index] = f32::reinterpret(0x7fc00000u32);
        }
    }
}
