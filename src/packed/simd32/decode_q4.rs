//! Q4_K and Q5_K matvecs reuse packed words across their nibble planes.
//! The lane layout draws on ggml's Metal kernels (see LICENSE.ggml).
use super::{CubeTensor, DType, Shape};
use cubecl::prelude::*;
use half::f16;

#[cube(launch_unchecked)]
fn decode(
    input: &Tensor<f32>,
    raw: &Tensor<u16>,
    output: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] expert: usize,
    #[comptime] q5: bool,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let row0 = (group * 4 + UNIT_POS_X as usize / 32) * 2;
    if row0 >= rows {
        terminate!();
    }
    let lane = UNIT_POS_X as usize % 32;
    let block_lane = lane / 8;
    let within = lane % 8;
    let pair = within / 4;
    let start = (within % 4) * 8;
    let blocks = comptime!(columns / 256);
    let mut sums = Array::<f32>::new(2usize);
    let mut block0 = 0usize;
    while block0 < blocks {
        let block = block0 + block_lane;
        if block < blocks {
            // The four eight-value regions use the low/high nibbles of two
            // common payload ranges. Their activations are shared by two rows.
            let k = block * 256 + pair * 64 + start;
            let mut x = Array::<f32>::new(32usize);
            let mut x_sums = Array::<f32>::new(8usize);
            #[unroll]
            for j in 0..8 {
                let a = input[k + j];
                let b = input[k + 32 + j];
                let c = input[k + 128 + j];
                let d = input[k + 160 + j];
                x[j] = a;
                x[8 + j] = b;
                x[16 + j] = c;
                x[24 + j] = d;
                x_sums[j % 2] += a;
                x_sums[2 + j % 2] += b;
                x_sums[4 + j % 2] += c;
                x_sums[6 + j % 2] += d;
            }
            let xa = x_sums[0] + x_sums[1];
            let xb = x_sums[2] + x_sums[3];
            let xc = x_sums[4] + x_sums[5];
            let xd = x_sums[6] + x_sums[7];
            #[unroll]
            for r in 0..2 {
                let row = row0 + r;
                if row < rows {
                    let p = ((expert * rows + row) * blocks + block)
                        * comptime!(if q5 { 88usize } else { 72usize });
                    let d = f32::cast_from(f16::reinterpret(raw[p]));
                    let dmin = f32::cast_from(f16::reinterpret(raw[p + 1]));
                    let low_scale = u32::cast_from(raw[p + 2 + pair]);
                    let low_minimum = u32::cast_from(raw[p + 4 + pair]);
                    let extra = u32::cast_from(raw[p + 6 + pair]);
                    let scales_ab = low_scale & 0x3f3f;
                    let minima_ab = low_minimum & 0x3f3f;
                    let scales_cd = (extra & 0x0f0f) | ((low_scale & 0xc0c0) >> 2);
                    let minima_cd = ((extra >> 4) & 0x0f0f) | ((low_minimum & 0xc0c0) >> 2);
                    let q =
                        p + comptime!(if q5 { 24usize } else { 8usize }) + pair * 16 + start / 2;
                    let mut dots = Array::<f32>::new(8usize);
                    #[unroll]
                    for j in 0..4 {
                        let ab = u32::cast_from(raw[q + j]);
                        let cd = u32::cast_from(raw[q + 32 + j]);
                        let mut high_ab = 0u32;
                        let mut high_cd = 0u32;
                        if comptime!(q5) {
                            let high = u32::cast_from(raw[p + 8 + start / 2 + j])
                                >> u32::cast_from(pair * 2);
                            high_ab = high;
                            high_cd = high >> 4;
                        }
                        // Keep nibble positions during accumulation and apply
                        // their exact powers of two after the local dot.
                        dots[0] +=
                            x[2 * j] * f32::cast_from((ab & 0x000f) | ((high_ab & 0x0001) << 4));
                        dots[1] += x[2 * j + 1]
                            * f32::cast_from((ab & 0x0f00) | ((high_ab & 0x0100) << 4));
                        dots[2] += x[8 + 2 * j]
                            * f32::cast_from((ab & 0x00f0) | ((high_ab & 0x0002) << 7));
                        dots[3] += x[8 + 2 * j + 1]
                            * f32::cast_from((ab & 0xf000) | ((high_ab & 0x0200) << 7));
                        dots[4] += x[16 + 2 * j]
                            * f32::cast_from((cd & 0x000f) | ((high_cd & 0x0001) << 4));
                        dots[5] += x[16 + 2 * j + 1]
                            * f32::cast_from((cd & 0x0f00) | ((high_cd & 0x0100) << 4));
                        dots[6] += x[24 + 2 * j]
                            * f32::cast_from((cd & 0x00f0) | ((high_cd & 0x0002) << 7));
                        dots[7] += x[24 + 2 * j + 1]
                            * f32::cast_from((cd & 0xf000) | ((high_cd & 0x0200) << 7));
                    }
                    let da = dots[0] + dots[1] * (1.0f32 / 256.0f32);
                    let db = (dots[2] + dots[3] * (1.0f32 / 256.0f32)) * (1.0f32 / 16.0f32);
                    let dc = dots[4] + dots[5] * (1.0f32 / 256.0f32);
                    let dd = (dots[6] + dots[7] * (1.0f32 / 256.0f32)) * (1.0f32 / 16.0f32);
                    let weighted = da * f32::cast_from(scales_ab & 255)
                        + db * f32::cast_from(scales_ab >> 8)
                        + dc * f32::cast_from(scales_cd & 255)
                        + dd * f32::cast_from(scales_cd >> 8);
                    let minimum = xa * f32::cast_from(minima_ab & 255)
                        + xb * f32::cast_from(minima_ab >> 8)
                        + xc * f32::cast_from(minima_cd & 255)
                        + xd * f32::cast_from(minima_cd >> 8);
                    sums[r] += d * weighted - dmin * minimum;
                }
            }
        }
        block0 += 4;
    }
    #[unroll]
    for r in 0..2 {
        let result = plane_sum(sums[r]);
        if lane == 0 && row0 + r < rows {
            output[row0 + r] = result;
        }
    }
}

pub(super) fn launch(
    input: CubeTensor,
    packed: CubeTensor,
    rows: usize,
    columns: usize,
    expert: usize,
    shape: Shape,
    q5: bool,
) -> CubeTensor {
    input.assert_is_on_same_device(&packed);
    assert_eq!(input.dtype, DType::F32);
    assert_eq!(packed.dtype, DType::U8);
    assert!(rows > 0 && columns > 0 && columns % 256 == 0);
    assert_eq!(shape.num_elements(), rows);
    assert_eq!(input.meta.num_elements(), columns);
    assert_eq!(packed.meta.num_elements() % 2, 0);
    let required = expert
        .checked_add(1)
        .and_then(|n| n.checked_mul(rows))
        .and_then(|n| n.checked_mul(columns / 256))
        .and_then(|n| n.checked_mul(if q5 { 176 } else { 144 }))
        .expect("K-quant payload size overflow");
    assert!(packed.meta.num_elements() >= required);
    // The caller supplies contiguous F32 input and packed K-quant bytes. Every
    // block starts on a u16 boundary; this view aliases the same allocation.
    let words = CubeTensor::new_contiguous(
        packed.client.clone(),
        packed.device.clone(),
        Shape::new([packed.meta.num_elements() / 2]),
        packed.handle.clone(),
        DType::U16,
    );
    let output = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape,
        input.client.empty(rows * 4),
        DType::F32,
    );
    let groups = rows.div_ceil(8);
    let gx = groups.min(65535);
    unsafe {
        decode::launch_unchecked(
            &input.client,
            CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1),
            CubeDim::new_1d(128),
            input.clone().into_tensor_arg(),
            words.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            rows,
            columns,
            expert,
            q5,
        );
    }
    output
}
