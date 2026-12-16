//! Q6_K decode with paired nibble and high-bit reuse. The original GGUF
//! allocation is borrowed as aligned u16 words; no weight conversion occurs.
use burn::tensor::{DType, Shape};
use burn_cubecl::{CubeDevice, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;
use half::f16;

pub(super) fn launch(
    input: CubeTensor,
    packed: CubeTensor,
    rows: usize,
    columns: usize,
    expert: usize,
    shape: Shape,
) -> CubeTensor {
    input.assert_is_on_same_device(&packed);
    assert!(matches!(input.device, CubeDevice::Wgpu(_)));
    assert_eq!(input.dtype, DType::F32);
    assert_eq!(packed.dtype, DType::U8);
    assert_eq!(input.meta.num_elements(), columns);
    assert_eq!(shape.num_elements(), rows);
    assert!(rows > 0 && columns > 0 && columns % 256 == 0);
    assert!(rows <= u32::MAX as usize);
    assert_eq!(packed.meta.num_dims(), 1);
    assert_eq!(packed.meta.strides()[0], 1);
    let packed_bytes = packed.meta.num_elements();
    assert_eq!(packed_bytes % 2, 0);
    let needed_bytes = rows
        .checked_mul(columns / 256)
        .and_then(|n| n.checked_mul(210))
        .and_then(|n| expert.checked_add(1).and_then(|e| n.checked_mul(e)))
        .expect("Q6_K weight size overflow");
    assert!(packed_bytes >= needed_bytes);
    let input = into_contiguous(input);
    // Q6_K blocks are 210 bytes: every block, payload-word and d offset is
    // u16 aligned, while alternating blocks are not u32 aligned. This view
    // shares the original handle and never allocates another weight buffer.
    let words = CubeTensor::new_contiguous(
        packed.client.clone(),
        packed.device.clone(),
        Shape::new([packed_bytes / 2]),
        packed.handle.clone(),
        DType::U16,
    );
    let out = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape,
        input.client.empty(rows * 4),
        DType::F32,
    );
    let groups = rows.div_ceil(8);
    let grid_x = groups.min(65535);
    unsafe {
        decode::launch_unchecked(
            &input.client,
            CubeCount::Static(grid_x as u32, groups.div_ceil(grid_x) as u32, 1),
            CubeDim::new_1d(128),
            input.clone().into_tensor_arg(),
            words.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows,
            columns,
            expert,
        );
    }
    out
}

#[cube]
fn signed_scale(words: &Tensor<u16>, byte_offset: usize) -> f32 {
    let word = u32::cast_from(words[byte_offset / 2]);
    let byte = u8::cast_from((word >> u32::cast_from((byte_offset % 2) * 8)) & 255);
    f32::cast_from(i8::reinterpret(byte))
}

#[cube(launch_unchecked)]
fn decode(
    input: &Tensor<f32>,
    words: &Tensor<u16>,
    out: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] expert: usize,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let plane = UNIT_POS_X as usize / 32;
    let lane = UNIT_POS_X as usize % 32;
    let row0 = (group * 4 + plane) * 2;
    if row0 >= rows {
        terminate!();
    }
    // Two K-blocks per SIMD. Each of the 16 lanes within a block owns four
    // adjacent j values in all four quant groups of one 128-value half-block.
    let lane_block = lane / 16;
    let within = lane % 16;
    let half_block = within / 8;
    let j0 = (within % 8) * 4;
    let mut sums = Array::<f32>::new(2usize);
    let mut block0 = 0usize;
    while block0 < columns / 256 {
        let block = block0 + lane_block;
        if block < columns / 256 {
            let mut xs = Array::<f32>::new(16usize);
            #[unroll]
            for t in 0..4 {
                #[unroll]
                for j in 0..4 {
                    xs[t * 4 + j] = input[block * 256 + half_block * 128 + t * 32 + j0 + j];
                }
            }
            #[unroll]
            for r in 0..2 {
                let row = row0 + r;
                if row < rows {
                    let p = ((expert * rows + row) * (columns / 256) + block) * 210;
                    let d = f32::cast_from(f16::reinterpret(words[(p + 208) / 2]));
                    let sc = p + 192 + half_block * 8 + j0 / 16;
                    let s0 = d * signed_scale(words, sc);
                    let s1 = d * signed_scale(words, sc + 2);
                    let s2 = d * signed_scale(words, sc + 4);
                    let s3 = d * signed_scale(words, sc + 6);
                    let mut dot0 = 0.0f32;
                    let mut dot1 = 0.0f32;
                    let mut dot2 = 0.0f32;
                    let mut dot3 = 0.0f32;
                    #[unroll]
                    for pair in 0..2 {
                        let j = j0 + pair * 2;
                        let l0 = u32::cast_from(words[(p + half_block * 64 + j) / 2]);
                        let l1 = u32::cast_from(words[(p + half_block * 64 + 32 + j) / 2]);
                        let h = u32::cast_from(words[(p + 128 + half_block * 32 + j) / 2]);
                        #[unroll]
                        for b in 0..2 {
                            let lo0 = (l0 >> u32::cast_from(b * 8)) & 255;
                            let lo1 = (l1 >> u32::cast_from(b * 8)) & 255;
                            let hi = (h >> u32::cast_from(b * 8)) & 255;
                            let c0 =
                                f32::cast_from(i32::cast_from((lo0 & 15) | ((hi & 3) << 4)) - 32);
                            let c1 =
                                f32::cast_from(i32::cast_from((lo1 & 15) | ((hi & 12) << 2)) - 32);
                            let c2 = f32::cast_from(i32::cast_from((lo0 >> 4) | (hi & 48)) - 32);
                            let c3 =
                                f32::cast_from(i32::cast_from((lo1 >> 4) | ((hi & 192) >> 2)) - 32);
                            let xj = pair * 2 + b;
                            dot0 += xs[xj] * c0;
                            dot1 += xs[4 + xj] * c1;
                            dot2 += xs[8 + xj] * c2;
                            dot3 += xs[12 + xj] * c3;
                        }
                    }
                    // Keep d*scale before multiplying the dot, as in the
                    // existing kernel; only lane ownership/reduction changes.
                    sums[r] += s0 * dot0 + s1 * dot1 + s2 * dot2 + s3 * dot3;
                }
            }
        }
        block0 += 2;
    }
    #[unroll]
    for r in 0..2 {
        let sum = plane_sum(sums[r]);
        if lane == 0 && row0 + r < rows {
            out[row0 + r] = sum;
        }
    }
}
