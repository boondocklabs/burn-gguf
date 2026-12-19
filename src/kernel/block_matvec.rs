//! Packed matvec over word-addressable blocks. One subgroup computes one row.
use crate::quantized_format::gguf::block_dot::{BlockDotFormat, DotWord};
use cubecl::prelude::*;

/// Read native FP32 weights through a word view of the GGUF storage.
/// When splitting columns, launch one workgroup per output row.
#[cube(launch_unchecked)]
pub(crate) fn matvec_f32(
    input: &Tensor<f32>,
    weights: &Tensor<u32>,
    output: &mut Tensor<f32>,
    first_row: usize,
    #[comptime] columns: usize,
    #[comptime] partitions: usize,
) {
    let plane = PLANE_DIM as usize;
    let work = CUBE_POS * (CUBE_DIM as usize / plane) + PLANE_POS as usize;
    let row = work / partitions;
    if row >= output.len() {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let base = (first_row + row) * columns;
    let start = work % partitions * (columns / partitions);
    let end = start + columns / partitions;
    let mut sum = 0.0f32;
    for col in range_stepped(start + lane, end, plane) {
        sum += input[col] * f32::reinterpret(weights[base + col]);
    }
    let sum = plane_sum(sum);
    if comptime!(partitions > 1) {
        let mut partials = Shared::<[f32]>::new_slice(partitions);
        if lane == 0 {
            partials[PLANE_POS as usize] = sum;
        }
        sync_cube();
        if UNIT_POS_X == 0 {
            let mut total = 0.0f32;
            #[unroll]
            for partition in 0..partitions {
                total += partials[partition];
            }
            output[row] = total;
        }
    } else if lane == 0 {
        output[row] = sum;
    }
}

#[cube(launch_unchecked)]
pub(crate) fn matvec<Q: BlockDotFormat>(
    input: &Tensor<f32>,
    weights: &Tensor<u32>,
    up: ComptimeOption<&Tensor<u32>>,
    ids: ComptimeOption<&Tensor<i32>>,
    output: &mut Tensor<f32>,
    expert_offset: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] experts: usize,
    #[comptime] expanded: bool,
    #[comptime] vectorized_input: bool,
) {
    let plane = PLANE_DIM as usize;
    let row = CUBE_POS * (CUBE_DIM as usize / plane) + PLANE_POS as usize;
    if row >= output.len() {
        terminate!();
    }
    let route = row / rows;
    let lane = UNIT_POS_PLANE as usize;
    let mut expert = expert_offset;
    if comptime!(ids.is_some()) {
        let id = ids.unwrap()[route];
        if id < 0 || usize::cast_from(id) >= experts {
            if lane == 0 {
                output[row] = f32::NAN;
            }
            terminate!();
        }
        expert = usize::cast_from(id);
    }
    let input_base = if comptime!(expanded) {
        route * columns
    } else {
        0usize.runtime()
    };
    let value = dot_row::<Q>(
        input,
        weights,
        up,
        input_base,
        expert * rows + row % rows,
        columns,
        vectorized_input,
    );
    if lane == 0 {
        output[row] = value;
    }
}

/// Project one shared input against two independently packed matrices.
#[cube(launch_unchecked)]
pub(crate) fn matvec_pair<Q: BlockDotFormat>(
    input: &Tensor<f32>,
    left: &Tensor<u32>,
    right: &Tensor<u32>,
    left_out: &mut Tensor<f32>,
    right_out: &mut Tensor<f32>,
    #[comptime] left_planes: usize,
    #[comptime] columns: usize,
    #[comptime] vectorized_input: bool,
) {
    let plane = PLANE_DIM as usize;
    let row = CUBE_POS * (CUBE_DIM as usize / plane) + PLANE_POS as usize;
    if row < left_planes {
        if row < left_out.len() {
            let value = dot_row::<Q>(
                input,
                left,
                ComptimeOption::new_None(),
                0,
                row,
                columns,
                vectorized_input,
            );
            if UNIT_POS_PLANE == 0 {
                left_out[row] = value;
            }
        }
    } else {
        let row = row - left_planes;
        if row < right_out.len() {
            let value = dot_row::<Q>(
                input,
                right,
                ComptimeOption::new_None(),
                0,
                row,
                columns,
                vectorized_input,
            );
            if UNIT_POS_PLANE == 0 {
                right_out[row] = value;
            }
        }
    }
}

#[cube]
fn dot_row<Q: BlockDotFormat>(
    input: &Tensor<f32>,
    weights: &Tensor<u32>,
    up: ComptimeOption<&Tensor<u32>>,
    input_base: usize,
    weight_row: usize,
    #[comptime] columns: usize,
    #[comptime] vectorized_input: bool,
) -> f32 {
    let blocks = comptime!(columns / 256);
    let weight_block = weight_row * blocks;
    let lane = UNIT_POS_PLANE as usize;
    let pair = lane / 8;
    let quartet = lane % 8;
    let mut sum = 0.0f32;
    let mut sum_up = 0.0f32;
    for block in 0..blocks {
        let low = input_base + block * 256 + pair * 64 + quartet * 4;
        let input_low = load_quartet(input, low, vectorized_input);
        let input_high = load_quartet(input, low + 32, vectorized_input);
        let (gate0, gate1) = Q::read_pair(weights.as_slice(), weight_block + block, pair, quartet);
        sum += dot(input_low, gate0) + dot(input_high, gate1);
        if comptime!(up.is_some()) {
            let (up0, up1) =
                Q::read_pair(up.unwrap().as_slice(), weight_block + block, pair, quartet);
            sum_up += dot(input_low, up0) + dot(input_high, up1);
        }
    }
    let gate = plane_sum(sum);
    if comptime!(up.is_some()) {
        gate / (1.0f32 + (-gate).exp()) * plane_sum(sum_up)
    } else {
        gate
    }
}

#[cube]
fn load_quartet(
    input: &Tensor<f32>,
    offset: usize,
    #[comptime] vectorized: bool,
) -> Vector<f32, Const<4>> {
    if comptime!(vectorized) {
        input
            .as_slice()
            .as_vectorized()
            .with_vector_size::<Const<4>>()[offset / 4]
    } else {
        let mut values = Vector::<f32, Const<4>>::empty();
        #[unroll]
        for i in 0usize..4 {
            values.insert(i, input[offset + i]);
        }
        values
    }
}

#[cube]
fn dot(input: Vector<f32, Const<4>>, weight: DotWord) -> f32 {
    let mut sum = 0.0f32;
    #[unroll]
    for i in 0usize..4 {
        let code = (weight.codes >> u32::cast_from(8 * i)) & 255u32;
        sum += input.extract(i) * (weight.scale * f32::cast_from(code) + weight.bias);
    }
    sum
}

/// Each 32-lane plane consumes four Q8_0 blocks per iteration. Eight lanes
/// share a scale and each reads two consecutive pairs of signed bytes.
#[cube(launch_unchecked)]
pub(crate) fn matvec_q8(
    input: &Tensor<f32>,
    words: &Tensor<u16>,
    output: &mut Tensor<f32>,
    first_row: usize,
    #[comptime] columns: usize,
    #[comptime] vectorized_input: bool,
) {
    let row = CUBE_POS * (CUBE_DIM as usize / 32) + PLANE_POS as usize;
    if row >= output.len() {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let mut sum = 0.0f32;
    for i in 0..columns / 128 {
        let block = (first_row + row) * (columns / 32) + i * 4 + lane / 8;
        let scale = f32::cast_from(half::f16::reinterpret(words[block * 17]));
        let pair = block * 17 + 1 + (lane % 8) * 2;
        let x = load_quartet(input, i * 128 + lane * 4, vectorized_input);
        #[unroll]
        for j in 0usize..2 {
            let bits = u32::cast_from(words[pair + j]);
            let lo = (i32::cast_from(bits & 255) ^ 128) - 128;
            let hi = (i32::cast_from(bits >> 8) ^ 128) - 128;
            sum += x.extract(j * 2) * (scale * f32::cast_from(lo));
            sum += x.extract(j * 2 + 1) * (scale * f32::cast_from(hi));
        }
    }
    let value = plane_sum(sum);
    if lane == 0 {
        output[row] = value;
    }
}
