//! Single-token routed Q4_0 projections. Each warp reads four GGUF blocks
//! per iteration. Eight lanes share one scale and decode four weights each.
use super::{CubeTensor, DType, Shape};
use cubecl::prelude::*;
use half::f16;

#[cube(launch_unchecked)]
fn routed_q4(
    input: &Tensor<f32>,
    words: &Tensor<u16>,
    ids: &Tensor<i32>,
    out: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] experts: usize,
    #[comptime] expanded: bool,
) {
    let index = CUBE_POS_X as usize * 4 + PLANE_POS as usize;
    let route = index / rows;
    let lane = UNIT_POS_PLANE as usize;
    let expert = ids[route];
    if expert < 0 || expert >= i32::cast_from(experts) {
        if lane == 0 {
            out[index] = f32::reinterpret(0x7fc00000u32);
        }
        terminate!();
    }
    let row = usize::cast_from(expert) * rows + index % rows;
    let start = if comptime!(expanded) {
        route * columns
    } else {
        0usize.runtime()
    };
    let mut sum = 0.0f32.runtime();
    for group in 0..columns / 512 {
        #[unroll]
        for j in 0usize..4 {
            let block = group * 16 + j * 4 + lane / 8;
            let base = (row * (columns / 32) + block) * 9;
            let scale = f32::cast_from(f16::reinterpret(words[base]));
            let bits = u32::cast_from(words[base + 1 + lane % 8]);
            let x = start + block * 32 + lane % 8 * 2;
            let mut dot = 0.0f32;
            #[unroll]
            for k in 0usize..4 {
                let shift = (k % 2) * 8 + (k / 2) * 4;
                let code = (bits >> u32::cast_from(shift)) & 15;
                dot += input[x + k % 2 + (k / 2) * 16] * (f32::cast_from(code) - 8.0f32);
            }
            sum += dot * scale;
        }
    }
    let value = plane_sum(sum);
    if lane == 0 {
        out[index] = value;
    }
}

pub(in crate::packed) fn launch(
    input: CubeTensor,
    packed: CubeTensor,
    ids: CubeTensor,
    shape: Shape,
    columns: usize,
    experts: usize,
    expanded: bool,
) -> CubeTensor {
    let rows = shape[2];
    let count = shape.num_elements();
    let out = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape,
        input.client.empty(count * size_of::<f32>()),
        DType::F32,
    );
    let words = CubeTensor::new_contiguous(
        packed.client,
        packed.device,
        Shape::new([packed.meta.num_elements() / 2]),
        packed.handle,
        DType::U16,
    );
    // The caller validates the aligned Q4_0 payload and a whole number of
    // four-warp blocks. Only the selected expert indices are data-dependent.
    unsafe {
        routed_q4::launch_unchecked(
            &input.client,
            CubeCount::new_1d((count / 4) as u32),
            CubeDim::new_1d(128),
            input.clone().into_tensor_arg(),
            words.into_tensor_arg(),
            ids.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows,
            columns,
            experts,
            expanded,
        );
    }
    out
}
