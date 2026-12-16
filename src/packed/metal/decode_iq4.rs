//! IQ4_XS matvec experiment: each packed payload byte serves both nibble halves.
//! The U32 view aliases the original GGUF allocation; no weights are repacked.
use super::{CubeDevice, CubeTensor, DType, Shape, into_contiguous};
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
    assert!(rows > 0 && columns > 0 && columns % 256 == 0);
    assert_eq!(input.meta.num_elements(), columns);
    assert_eq!(shape.num_elements(), rows);
    let input = into_contiguous(input);
    let packed = into_contiguous(packed);
    let needed = rows
        .checked_mul(columns / 256)
        .and_then(|n| n.checked_mul(136))
        .and_then(|n| n.checked_mul(expert.checked_add(1)?))
        .expect("IQ4_XS tensor byte count overflow");
    let byte_count = packed.meta.num_elements();
    assert!(byte_count >= needed && byte_count % 4 == 0);
    // IQ4_XS blocks are 136 bytes: every block header and payload starts at a
    // U32-aligned offset. PackedWeight's flat allocation remains shared here.
    let raw = CubeTensor::new_contiguous(
        packed.client.clone(),
        packed.device.clone(),
        Shape::new([byte_count / 4]),
        packed.handle.clone(),
        DType::U32,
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
    // Four SIMD groups, each computing two rows. The kernel guards odd rows
    // and an odd number of K blocks before accessing either allocation.
    unsafe {
        matvec::launch_unchecked(
            &input.client,
            CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1),
            CubeDim::new_1d(128),
            input.clone().into_tensor_arg(),
            raw.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            rows,
            columns,
            expert,
        );
    }
    output
}

#[cube(launch_unchecked)]
fn matvec(
    input: &Tensor<f32>,
    raw: &Tensor<u32>,
    out: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] expert: usize,
) {
    let unit = UNIT_POS_X as usize;
    let mut lut = Shared::<[f32]>::new_slice(16usize);
    if unit < 16 {
        // Exact IQ4 nonlinear levels, matching the existing packed-byte helper:
        // [-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113].
        let code = u32::cast_from(unit);
        let lo = select(code < 4, 0xbfad9881u32, 0xf6eaddcfu32);
        let hi = select(code < 12, 0x26190d01u32, 0x71594535u32);
        let word = select(code < 8, lo, hi);
        lut[unit] = f32::cast_from(i8::reinterpret(u8::cast_from(
            (word >> ((code % 4) * 8)) & 255,
        )));
    }
    // Every thread reaches the shared-LUT barrier, including extra grid groups
    // and SIMD groups whose first output row lies outside an odd row tail.
    sync_cube();
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let row0 = (group * 4 + unit / 32) * 2;
    if row0 >= rows {
        terminate!();
    }
    let lane = unit % 32;
    let lane_block = lane / 16;
    let within = lane % 16;
    let g = within / 2;
    let j0 = (within % 2) * 8;
    let blocks = comptime!(columns / 256);
    let mut sums = Array::<f32>::new(2usize);
    let mut block0 = 0usize;
    while block0 < blocks {
        let block = block0 + lane_block;
        if block < blocks {
            let mut low_x = Array::<f32>::new(8usize);
            let mut high_x = Array::<f32>::new(8usize);
            #[unroll]
            for j in 0..8 {
                let k = block * 256 + g * 32 + j0 + j;
                low_x[j] = input[k];
                high_x[j] = input[k + 16];
            }
            #[unroll]
            for r in 0..2 {
                let row = row0 + r;
                if row < rows {
                    let p = ((expert * rows + row) * blocks + block) * 34;
                    let header = raw[p];
                    let scale_l = raw[p + 1];
                    let sc = ((scale_l >> u32::cast_from(g * 4)) & 15)
                        | (((header >> u32::cast_from(16 + g * 2)) & 3) << 4);
                    let scale = f32::cast_from(f16::reinterpret(u16::cast_from(header & 65535)))
                        * f32::cast_from(i32::cast_from(sc) - 32);
                    let mut dot = Array::<f32>::new(4usize);
                    #[unroll]
                    for w in 0..2 {
                        // Eight bytes/lane (two words), reused for eight low
                        // and eight high nibbles from this 32-value scale group.
                        let packed = raw[p + 2 + g * 4 + j0 / 4 + w];
                        #[unroll]
                        for b in 0..4 {
                            let codes = (packed >> u32::cast_from(b * 8)) & 255;
                            let lo = usize::cast_from(codes & 15);
                            let hi = usize::cast_from(codes >> 4);
                            let j = w * 4 + b;
                            dot[b] += low_x[j] * lut[lo];
                            dot[b] += high_x[j] * lut[hi];
                        }
                    }
                    sums[r] += scale * ((dot[0] + dot[1]) + (dot[2] + dot[3]));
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
