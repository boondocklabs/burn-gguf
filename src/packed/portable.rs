//! Portable packed GGUF kernels for CUDA and WGPU.
#[cfg(feature = "vulkan")]
use super::vulkan_q8::{Q8Operation, use_paired_q8};
use super::{CubeTensor, DType, Shape};
#[cfg(feature = "vulkan")]
pub(crate) use crate::quantized_format::gguf::tables::release_device_tables;
pub use crate::quantized_format::gguf::tables::tables;
#[cfg(feature = "metal")]
pub(super) use crate::quantized_format::gguf::{
    iq4::iq4_value,
    tables::{IQ2XXS, IQ3XXS, sign_pattern},
};
use crate::quantized_format::{QuantDecode, gguf::*};
use cubecl::{
    CubeTuneId,
    prelude::*,
    tune::{LocalTuner, Tunable, TunableSet},
};
use half::f16;

#[cfg(feature = "kernel-bench")]
pub mod kernel_launch {
    pub use super::{
        embedding::launch_unchecked as embedding, input_adjoint::launch_unchecked as input_adjoint,
        matmul::launch_unchecked as matmul,
        matmul_block_pair_16::launch_unchecked as matmul_block_pair_16,
        q8_swiglu::launch_unchecked as q8_swiglu, q8_three::launch_unchecked as q8_three,
        routed_matmul::launch_unchecked as routed_matmul, tables,
    };
}

#[cube]
fn b(raw: &Tensor<u8>, i: usize) -> usize {
    usize::cast_from(raw[i])
}
#[cube]
fn short(raw: &Tensor<u8>, p: usize) -> usize {
    b(raw, p) | (b(raw, p + 1) << 8)
}
#[cube]
fn hf(raw: &Tensor<u8>, p: usize) -> f32 {
    f32::cast_from(f16::reinterpret(u16::cast_from(short(raw, p))))
}
#[cube]
fn fb(x: usize) -> f32 {
    f32::reinterpret(u32::cast_from(x))
}
#[cube]
fn fl(x: usize) -> f32 {
    f32::cast_from(x)
}
#[cfg(feature = "metal")]
#[cube]
pub(super) fn basic_weight(raw: &Tensor<u8>, i: usize, #[comptime] format: u32) -> f32 {
    dequantize_f32(raw, ComptimeOption::new_None(), i, format)
}

#[cube]
fn weight(raw: &Tensor<u8>, tables: &Tensor<u32>, i: usize, #[comptime] format: u32) -> f32 {
    if comptime!(format == crate::packed::Format::Q4_0_INTERLEAVED.id()) {
        return InterleavedQ4::<4>::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    if comptime!(format == crate::packed::Format::Q4_0_INTERLEAVED_16.id()) {
        return InterleavedQ4::<16>::dequantize::<f32>(raw, ComptimeOption::new_None(), i);
    }
    dequantize_f32(raw, ComptimeOption::Some(tables), i, format)
}

#[cube(launch_unchecked)]
fn embedding(
    ids: &Tensor<i32>,
    raw: &Tensor<u8>,
    tables: &Tensor<u32>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let i = group * 128 + UNIT_POS_X as usize;
    if i >= out.len() {
        terminate!();
    }
    let token = ids[i / cols];
    if token >= 0 && token < i32::cast_from(rows) {
        out[i] = weight(
            raw,
            tables,
            usize::cast_from(token) * cols + i % cols,
            format,
        );
    } else {
        out[i] = fb(0x7fc00000);
    }
}

#[cube(launch_unchecked)]
fn matmul(
    input: &Tensor<f32>,
    raw: &Tensor<u8>,
    tables: &Tensor<u32>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] expert: usize,
    #[comptime] tile: usize,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let plane = PLANE_DIM as usize;
    let work = group * (128 / plane) + UNIT_POS_X as usize / plane;
    let m = out.len() / rows;
    let row = work % rows;
    let token0 = (work / rows) * tile;
    if token0 >= m {
        terminate!();
    }
    // Each lane accumulates a strided slice of the input. Share decoded
    // weights across a few tokens without expanding the matrix.
    let lane = UNIT_POS_PLANE as usize;
    let mut sums = Array::<f32>::new(tile);
    #[unroll]
    for t in 0..tile {
        sums[t] = 0.0f32;
    }
    for section in 0..(cols + plane - 1) / plane {
        let k = section * plane + lane;
        if k < cols {
            let w = weight(raw, tables, (expert * rows + row) * cols + k, format);
            #[unroll]
            for t in 0..tile {
                let token = token0 + t;
                if token < m {
                    sums[t] += input[token * cols + k] * w;
                }
            }
        }
    }
    #[unroll]
    for t in 0..tile {
        let sum = plane_sum(sums[t]);
        if lane == 0 && token0 + t < m {
            out[(token0 + t) * rows + row] = sum;
        }
    }
}

#[cfg(feature = "cuda")]
#[cube]
fn q4_block_weight(raw: &Tensor<u8>, block: usize, lane: usize) -> f32 {
    let offset = block * 18;
    let code = (b(raw, offset + 2 + lane % 16) >> (4 * (lane / 16))) & 15;
    hf(raw, offset) * (fl(code) - 8.0f32)
}

#[cfg(feature = "cuda")]
#[cube(launch_unchecked)]
fn q4_decode_matvec(
    input: &Tensor<f32>,
    raw: &Tensor<u8>,
    out: &mut Tensor<f32>,
    #[comptime] blocks: usize,
    #[comptime] unroll: usize,
    #[comptime] rows_per_cta: usize,
) {
    let row = CUBE_POS_X as usize * rows_per_cta + UNIT_POS_X as usize / 32;
    let lane = UNIT_POS_PLANE as usize;
    let mut sum = 0.0f32.runtime();
    // Unroll weight loads while keeping each lane's FP32 accumulation order.
    for group in 0..blocks / unroll {
        #[unroll]
        for i in 0..unroll {
            let block = group * unroll + i;
            sum += input[block * 32 + lane] * q4_block_weight(raw, row * blocks + block, lane);
        }
    }
    let sum = plane_sum(sum);
    if lane == 0 {
        out[row] = sum;
    }
}

#[cfg(feature = "cuda")]
#[cube(launch_unchecked)]
fn q4_mixer_inject(
    input: &Tensor<f32>,
    raw: &Tensor<u8>,
    out: &mut Tensor<f32>,
    #[comptime] cols: usize,
    #[comptime] threads: usize,
) {
    let row = CUBE_POS_X as usize;
    let thread = UNIT_POS_X as usize;
    let mut weights = Shared::<[f32]>::new_slice(cols);
    // Decode the row in parallel. The first warp then accumulates
    // the staged weights in the original order to preserve rounding.
    for i in 0..cols / threads {
        let k = i * threads + thread;
        weights[k] = q4_block_weight(raw, row * (cols / 32) + k / 32, k % 32);
    }
    sync_cube();
    if thread < 32 {
        let mut sum = 0.0f32.runtime();
        for group in 0..cols / 256 {
            #[unroll]
            for i in 0..8 {
                let k = (group * 8 + i) * 32 + thread;
                sum += input[k] * weights[k];
            }
        }
        let sum = plane_sum(sum);
        if thread == 0 {
            out[row] = sum;
        }
    }
}

// A 16-lane plane shares one scale across the two halves of a 32-weight block.
// Q5_0 also shares each payload byte between the low and high nibble.
#[cfg(any(feature = "vulkan", feature = "kernel-bench"))]
#[cube(launch_unchecked)]
fn matmul_block_pair_16(
    input: &Tensor<f32>,
    raw: &Tensor<u8>,
    out: &mut Tensor<f32>,
    #[comptime] q5: bool,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] expert: usize,
    #[comptime] tile: usize,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let work = group * 8 + UNIT_POS_X as usize / 16;
    let row = work % rows;
    let token0 = (work / rows) * tile;
    let tokens = out.len() / rows;
    if token0 >= tokens {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let stride = comptime!(if q5 { 22usize } else { 34usize });
    let start = (expert * rows + row) * (cols / 32) * stride;
    let mut sums = Array::<f32>::new(tile);
    #[unroll]
    for t in 0..tile {
        sums[t] = 0.0f32;
    }
    for block in 0..cols / 32 {
        let p = start + block * stride;
        let scale = hf(raw, p);
        let (low, high) = if comptime!(q5) {
            let payload = b(raw, p + 6 + lane);
            let shift = lane % 8;
            let low_bit = (b(raw, p + 2 + lane / 8) >> shift) & 1;
            let high_bit = (b(raw, p + 4 + lane / 8) >> shift) & 1;
            (
                fl((payload & 15) | (low_bit << 4)) - 16.0,
                fl((payload >> 4) | (high_bit << 4)) - 16.0,
            )
        } else {
            (
                f32::cast_from(i8::reinterpret(raw[p + 2 + lane])),
                f32::cast_from(i8::reinterpret(raw[p + 18 + lane])),
            )
        };
        let col = block * 32 + lane;
        let w0 = scale * low;
        let w1 = scale * high;
        #[unroll]
        for t in 0..tile {
            if token0 + t < tokens {
                sums[t] += input[(token0 + t) * cols + col] * w0;
                sums[t] += input[(token0 + t) * cols + col + 16] * w1;
            }
        }
    }
    #[unroll]
    for t in 0..tile {
        let value = plane_sum(sums[t]);
        if lane == 0 && token0 + t < tokens {
            out[(token0 + t) * rows + row] = value;
        }
    }
}

#[cfg(feature = "metal")]
pub(super) fn compatibility(format: u32) -> bool {
    matches!(format, 16 | 18 | 22 | 29) || extra_gpu(format)
}

pub(super) use crate::loader::extra::supports as extra;

pub(super) fn extra_gpu(format: u32) -> bool {
    extra(format) || matches!(format, 27 | 28) || super::Format::q4_interleaved_blocks(format) != 0
}

// Snapshot before any work is queued so the forward path cannot change when
// a lazy operation is later executed. CUDA/Metal keep their tuned defaults.
pub(super) fn force() -> bool {
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE.get_or_init(|| std::env::var_os("BURN_GGUF_PORTABLE").is_some_and(|v| v == "1"))
}

/// Reconstruct block-scaled Q8 activations for the compatibility dot kernels.
#[cube(launch_unchecked)]
fn roundtrip_q8(input: &Tensor<f32>, output: &mut Tensor<f32>) {
    let first = ABSOLUTE_POS as usize * 32;
    if first >= input.len() {
        terminate!();
    }
    let count = (input.len() - first).min(32);
    let mut maximum = 0.0f32;
    for i in 0..count {
        maximum = maximum.max(input[first + i].abs());
    }
    let scale = maximum / 127.0;
    for i in 0..count {
        let mut value = 0.0f32;
        if scale > 0.0 {
            let normalized = input[first + i] / scale;
            let lower = normalized.floor();
            let fraction = normalized - lower;
            let odd = i32::cast_from(lower) & 1 != 0;
            let rounded =
                lower + select(fraction > 0.5 || (fraction == 0.5 && odd), 1.0f32, 0.0f32);
            value = rounded.clamp(-127.0, 127.0) * scale;
        }
        output[first + i] = value;
    }
}

pub(super) fn roundtrip_q8_activations(input: CubeTensor) -> CubeTensor {
    assert_eq!(input.dtype, DType::F32);
    let shape = input.meta.shape().clone();
    let count = shape.num_elements();
    if count == 0 {
        return input;
    }
    let output = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape,
        input.client.empty(count * 4),
        DType::F32,
    );
    let blocks = count.div_ceil(32 * 128);
    let gx = blocks.min(65535);
    unsafe {
        roundtrip_q8::launch_unchecked(
            &input.client,
            CubeCount::Static(gx as u32, blocks.div_ceil(gx) as u32, 1),
            CubeDim::new_1d(128),
            input.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
        );
    }
    output
}

pub(super) fn launch(
    input: CubeTensor,
    packed: CubeTensor,
    format: u32,
    rows: usize,
    cols: usize,
    expert: usize,
    shape: Shape,
    embed: bool,
) -> CubeTensor {
    let count = shape.num_elements();
    let out = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape,
        input.client.empty(count * 4),
        DType::F32,
    );
    if count == 0 {
        return out;
    }
    #[cfg(feature = "cuda")]
    if !embed
        && format == gguf_rs::GGMLType::Q4_0 as u32
        && count == rows
        && expert == 0
        && crate::target::Target::cube(&input.device) == crate::target::Target::Cuda
        && !force()
    {
        let mixer = cols == 10240 && matches!(rows, 4 | 320);
        let narrow = matches!(cols, 320 | 640 | 2560 | 6144)
            && (256..=10240).contains(&rows)
            && rows.is_multiple_of(4);
        if mixer || narrow {
            unsafe {
                let x = input.clone().into_tensor_arg();
                let y = out.clone().into_tensor_arg();
                if rows == 4 {
                    let threads = 320;
                    q4_mixer_inject::launch_unchecked(
                        &input.client,
                        CubeCount::new_1d(rows as u32),
                        CubeDim::new_1d(threads as u32),
                        x,
                        packed.into_tensor_arg(),
                        y,
                        cols,
                        threads,
                    );
                } else {
                    let blocks = cols / 32;
                    let unroll = if blocks.is_multiple_of(8) { 8 } else { 2 };
                    let rows_per_cta = 4;
                    q4_decode_matvec::launch_unchecked(
                        &input.client,
                        CubeCount::new_1d((rows / rows_per_cta) as u32),
                        CubeDim::new_1d((rows_per_cta * 32) as u32),
                        x,
                        packed.into_tensor_arg(),
                        y,
                        blocks,
                        unroll,
                        rows_per_cta,
                    );
                }
            }
            return out;
        }
    }
    let tile = if !embed && count / rows >= 4 { 4 } else { 1 };
    let groups = if embed {
        count.div_ceil(128)
    } else {
        let plane = (input.client.properties().hardware.plane_size_max as usize).clamp(1, 128);
        ((count / rows).div_ceil(tile) * rows).div_ceil(128 / plane)
    };
    let gx = groups.min(65535);
    let grid = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1);
    // The caller checks tensor bounds and contiguous layout; both kernels
    // explicitly guard excess dispatch lanes and partial token tiles.
    unsafe {
        if embed {
            embedding::launch_unchecked(
                &input.client,
                grid,
                CubeDim::new_1d(128),
                input.clone().into_tensor_arg(),
                packed.into_tensor_arg(),
                tables(&input).into_tensor_arg(),
                out.clone().into_tensor_arg(),
                format,
                rows,
                cols,
            );
        } else {
            #[cfg(feature = "vulkan")]
            let paired_q5 = format == gguf_rs::GGMLType::Q5_0 as u32
                && cols % 32 == 0
                && input.client.properties().hardware.plane_size_min == 16
                && input.client.properties().hardware.plane_size_max == 16;
            #[cfg(feature = "vulkan")]
            if paired_q5
                || (format == super::Format::Q8_0.id()
                    && use_paired_q8(&input, cols, Q8Operation::Projection))
            {
                matmul_block_pair_16::launch_unchecked(
                    &input.client,
                    grid,
                    CubeDim::new_1d(128),
                    input.clone().into_tensor_arg(),
                    packed.into_tensor_arg(),
                    out.clone().into_tensor_arg(),
                    paired_q5,
                    rows,
                    cols,
                    expert,
                    tile,
                );
                return out;
            }
            matmul::launch_unchecked(
                &input.client,
                grid,
                CubeDim::new_1d(128),
                input.clone().into_tensor_arg(),
                packed.into_tensor_arg(),
                tables(&input).into_tensor_arg(),
                out.clone().into_tensor_arg(),
                format,
                rows,
                cols,
                expert,
                tile,
            );
        }
    }
    out
}

#[cfg(any(feature = "vulkan", feature = "kernel-bench"))]
#[cube]
fn q8_pair(raw: &Tensor<u8>, block: usize, lane: usize) -> (f32, f32) {
    let scale = hf(raw, block);
    let low = f32::cast_from(i8::reinterpret(raw[block + 2 + lane]));
    let high = f32::cast_from(i8::reinterpret(raw[block + 18 + lane]));
    (scale * low, scale * high)
}

#[cfg(feature = "vulkan")]
pub(super) fn launch_q8_three(
    input: CubeTensor,
    q: CubeTensor,
    k: CubeTensor,
    v: CubeTensor,
    q_rows: usize,
    k_rows: usize,
    v_rows: usize,
    cols: usize,
) -> (CubeTensor, CubeTensor, CubeTensor) {
    let input = super::into_contiguous(input);
    let q = super::into_contiguous(q);
    let k = super::into_contiguous(k);
    let v = super::into_contiguous(v);
    let tokens = input.meta.shape()[0];
    let output = |rows| {
        CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            Shape::new([tokens, rows]),
            input.client.empty(tokens * rows * 4),
            DType::F32,
        )
    };
    let (out_q, out_k, out_v) = (output(q_rows), output(k_rows), output(v_rows));
    let tile = if tokens >= 4 { 4 } else { 1 };
    let total_rows = q_rows + k_rows + v_rows;
    let plane = (input.client.properties().hardware.plane_size_max as usize).clamp(1, 128);
    let groups = (tokens.div_ceil(tile) * total_rows).div_ceil(128 / plane);
    let gx = groups.min(65535);
    let paired = use_paired_q8(&input, cols, Q8Operation::Qkv);
    unsafe {
        q8_three::launch_unchecked(
            &input.client,
            CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1),
            CubeDim::new_1d(128),
            input.clone().into_tensor_arg(),
            q.into_tensor_arg(),
            k.into_tensor_arg(),
            v.into_tensor_arg(),
            out_q.clone().into_tensor_arg(),
            out_k.clone().into_tensor_arg(),
            out_v.clone().into_tensor_arg(),
            q_rows,
            k_rows,
            v_rows,
            cols,
            tile,
            paired,
        );
    }
    (out_q, out_k, out_v)
}

#[cfg(feature = "vulkan")]
pub(super) fn launch_q8_swiglu(
    input: CubeTensor,
    gate: CubeTensor,
    up: CubeTensor,
    rows: usize,
    cols: usize,
) -> CubeTensor {
    let input = super::into_contiguous(input);
    let gate = super::into_contiguous(gate);
    let up = super::into_contiguous(up);
    let tokens = input.meta.shape()[0];
    let out = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        Shape::new([tokens, rows]),
        input.client.empty(tokens * rows * 4),
        DType::F32,
    );
    let tile = if tokens >= 4 { 4 } else { 1 };
    let plane = (input.client.properties().hardware.plane_size_max as usize).clamp(1, 128);
    let groups = (tokens.div_ceil(tile) * rows).div_ceil(128 / plane);
    let gx = groups.min(65535);
    let paired = use_paired_q8(&input, cols, Q8Operation::SwiGlu);
    unsafe {
        q8_swiglu::launch_unchecked(
            &input.client,
            CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1),
            CubeDim::new_1d(128),
            input.clone().into_tensor_arg(),
            gate.into_tensor_arg(),
            up.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows,
            cols,
            tile,
            paired,
        );
    }
    out
}

#[cfg(any(feature = "vulkan", feature = "kernel-bench"))]
#[cube(launch_unchecked)]
fn q8_swiglu(
    input: &Tensor<f32>,
    gate: &Tensor<u8>,
    up: &Tensor<u8>,
    out: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] tile: usize,
    #[comptime] paired: bool,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let plane = PLANE_DIM as usize;
    let work = group * (128 / plane) + UNIT_POS_X as usize / plane;
    let row = work % rows;
    let token0 = (work / rows) * tile;
    let tokens = input.len() / cols;
    if token0 >= tokens {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let mut gates = Array::<f32>::new(tile);
    let mut ups = Array::<f32>::new(tile);
    #[unroll]
    for t in 0..tile {
        gates[t] = 0.0f32;
        ups[t] = 0.0f32;
    }
    if comptime!(paired) {
        for block in 0..cols / 32 {
            let col = block * 32 + lane;
            let p = (row * (cols / 32) + block) * 34;
            let (g0, g1) = q8_pair(gate, p, lane);
            let (u0, u1) = q8_pair(up, p, lane);
            #[unroll]
            for t in 0..tile {
                if token0 + t < tokens {
                    let x0 = input[(token0 + t) * cols + col];
                    let x1 = input[(token0 + t) * cols + col + 16];
                    gates[t] += x0 * g0;
                    gates[t] += x1 * g1;
                    ups[t] += x0 * u0;
                    ups[t] += x1 * u1;
                }
            }
        }
    } else {
        for section in 0..(cols + plane - 1) / plane {
            let col = section * plane + lane;
            if col < cols {
                let g = Q8_0::dequantize::<f32>(gate, ComptimeOption::new_None(), row * cols + col);
                let u = Q8_0::dequantize::<f32>(up, ComptimeOption::new_None(), row * cols + col);
                #[unroll]
                for t in 0..tile {
                    if token0 + t < tokens {
                        let x = input[(token0 + t) * cols + col];
                        gates[t] += x * g;
                        ups[t] += x * u;
                    }
                }
            }
        }
    }
    #[unroll]
    for t in 0..tile {
        let g = plane_sum(gates[t]);
        let u = plane_sum(ups[t]);
        if lane == 0 && token0 + t < tokens {
            out[(token0 + t) * rows + row] = (g / (1.0f32 + (-g).exp())) * u;
        }
    }
}

#[cfg(any(feature = "vulkan", feature = "kernel-bench"))]
#[cube(launch_unchecked)]
fn q8_three(
    input: &Tensor<f32>,
    q: &Tensor<u8>,
    k: &Tensor<u8>,
    v: &Tensor<u8>,
    out_q: &mut Tensor<f32>,
    out_k: &mut Tensor<f32>,
    out_v: &mut Tensor<f32>,
    #[comptime] q_rows: usize,
    #[comptime] k_rows: usize,
    #[comptime] v_rows: usize,
    #[comptime] cols: usize,
    #[comptime] tile: usize,
    #[comptime] paired: bool,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let plane = PLANE_DIM as usize;
    let work = group * (128 / plane) + UNIT_POS_X as usize / plane;
    let rows = q_rows + k_rows + v_rows;
    let row = work % rows;
    let token0 = (work / rows) * tile;
    let tokens = input.len() / cols;
    if token0 >= tokens {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let mut sums = Array::<f32>::new(tile);
    #[unroll]
    for t in 0..tile {
        sums[t] = 0.0f32;
    }
    if comptime!(paired) {
        for block in 0..cols / 32 {
            let col = block * 32 + lane;
            let (w0, w1) = if row < q_rows {
                q8_pair(q, (row * (cols / 32) + block) * 34, lane)
            } else if row < q_rows + k_rows {
                q8_pair(k, ((row - q_rows) * (cols / 32) + block) * 34, lane)
            } else {
                q8_pair(
                    v,
                    ((row - q_rows - k_rows) * (cols / 32) + block) * 34,
                    lane,
                )
            };
            #[unroll]
            for t in 0..tile {
                if token0 + t < tokens {
                    sums[t] += input[(token0 + t) * cols + col] * w0;
                    sums[t] += input[(token0 + t) * cols + col + 16] * w1;
                }
            }
        }
    } else {
        for section in 0..(cols + plane - 1) / plane {
            let col = section * plane + lane;
            if col < cols {
                let w = if row < q_rows {
                    Q8_0::dequantize::<f32>(q, ComptimeOption::new_None(), row * cols + col)
                } else if row < q_rows + k_rows {
                    Q8_0::dequantize::<f32>(
                        k,
                        ComptimeOption::new_None(),
                        (row - q_rows) * cols + col,
                    )
                } else {
                    Q8_0::dequantize::<f32>(
                        v,
                        ComptimeOption::new_None(),
                        (row - q_rows - k_rows) * cols + col,
                    )
                };
                #[unroll]
                for t in 0..tile {
                    if token0 + t < tokens {
                        sums[t] += input[(token0 + t) * cols + col] * w;
                    }
                }
            }
        }
    }
    #[unroll]
    for t in 0..tile {
        let sum = plane_sum(sums[t]);
        if lane == 0 && token0 + t < tokens {
            if row < q_rows {
                out_q[(token0 + t) * q_rows + row] = sum;
            } else if row < q_rows + k_rows {
                out_k[(token0 + t) * k_rows + row - q_rows] = sum;
            } else {
                out_v[(token0 + t) * v_rows + row - q_rows - k_rows] = sum;
            }
        }
    }
}

// Input adjoint dX = dY W[expert]. Adjacent lanes decode adjacent packed
// columns; each lane reuses a reconstructed value for four token rows. No
// dense weight matrix is materialized, just the F32 dX tensor.
#[cube(launch_unchecked)]
fn input_adjoint(
    grad: &Tensor<f32>,
    raw: &Tensor<u8>,
    tables: &Tensor<u32>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] expert: usize,
    #[comptime] column_tiles: usize,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let col = (group % column_tiles) * 128 + UNIT_POS_X as usize;
    let t0 = (group / column_tiles) * 4;
    let tokens = grad.shape(0);
    if col >= cols || t0 >= tokens {
        terminate!();
    }
    let mut sums = Array::<f32>::new(4usize);
    #[unroll]
    for t in 0..4 {
        sums[t] = 0.0f32;
    }
    for r in 0..rows {
        let w = weight(raw, tables, (expert * rows + r) * cols + col, format);
        #[unroll]
        for t in 0..4 {
            if t0 + t < tokens {
                sums[t] += grad[(t0 + t) * rows + r] * w;
            }
        }
    }
    #[unroll]
    for t in 0..4 {
        if t0 + t < tokens {
            out[(t0 + t) * cols + col] = sums[t];
        }
    }
}

pub(super) fn launch_input_adjoint(
    grad: CubeTensor,
    packed: CubeTensor,
    format: u32,
    rows: usize,
    cols: usize,
    expert: usize,
    shape: Shape,
) -> CubeTensor {
    let count = shape.num_elements();
    let out = CubeTensor::new_contiguous(
        grad.client.clone(),
        grad.device.clone(),
        shape,
        grad.client.empty(count * 4),
        DType::F32,
    );
    if count == 0 {
        return out;
    }
    let column_tiles = cols.div_ceil(128);
    let groups = grad.meta.shape()[0].div_ceil(4) * column_tiles;
    let gx = groups.min(65535);
    let tables = tables(&grad);
    // launch_gradient checked the contiguous inputs and packed expert span;
    // the kernel bounds-checks the token and column tails.
    unsafe {
        input_adjoint::launch_unchecked(
            &grad.client,
            CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1),
            CubeDim::new_1d(128),
            grad.clone().into_tensor_arg(),
            packed.into_tensor_arg(),
            tables.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            format,
            rows,
            cols,
            expert,
            column_tiles,
        );
    }
    out
}

#[cube(launch_unchecked)]
fn routed_matmul(
    input: &Tensor<f32>,
    raw: &Tensor<u8>,
    raw_up: ComptimeOption<&Tensor<u8>>,
    tables: &Tensor<u32>,
    ids: &Tensor<i32>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] up_format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] experts: usize,
    #[comptime] selected: usize,
    #[comptime] expanded: bool,
    #[comptime] planes_per_cube: usize,
    #[comptime] tile_rows: usize,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let tiles_per_route = comptime!(rows.div_ceil(tile_rows));
    let tile = group * planes_per_cube + UNIT_POS_X as usize / 32;
    let flat = tile / tiles_per_route;
    if flat >= ids.len() {
        terminate!();
    }
    let lane = UNIT_POS_X as usize % 32;
    let row = (tile % tiles_per_route) * tile_rows;
    let i = flat * rows + row;
    let expert = ids[flat];
    if expert < 0 || expert >= i32::cast_from(experts) {
        if lane == 0 {
            #[unroll]
            for r in 0..tile_rows {
                if comptime!(rows % tile_rows == 0) || row + r < rows {
                    out[i + r] = fb(0x7fc00000);
                }
            }
        }
        terminate!();
    }
    let token = if comptime!(expanded) {
        flat
    } else {
        flat / selected
    };
    let base = (usize::cast_from(expert) * rows + row) * cols;
    let mut sums = Array::<f32>::new(tile_rows);
    let mut up_sums = Array::<f32>::new(tile_rows);
    #[unroll]
    for r in 0..tile_rows {
        sums[r] = 0.0f32;
        up_sums[r] = 0.0f32;
    }
    let mut k = lane;
    while k < cols {
        let x = input[token * cols + k];
        #[unroll]
        for r in 0..tile_rows {
            if comptime!(rows % tile_rows == 0) || row + r < rows {
                let at = base + r * cols + k;
                sums[r] += x * weight(raw, tables, at, format);
                if comptime!(raw_up.is_some()) {
                    up_sums[r] += x * weight(raw_up.unwrap(), tables, at, up_format);
                }
            }
        }
        k += 32;
    }
    #[unroll]
    for r in 0..tile_rows {
        let sum = plane_sum(sums[r]);
        let write = lane == 0 && (comptime!(rows % tile_rows == 0) || row + r < rows);
        if comptime!(raw_up.is_some()) {
            let up = plane_sum(up_sums[r]);
            if write {
                out[i + r] = (sum / (1.0f32 + (-sum).exp())) * up;
            }
        } else if write {
            out[i + r] = sum;
        }
    }
}

static ROUTED_TUNER: LocalTuner<String, CubeTuneId> =
    LocalTuner::new("burn-gguf-portable-routed-v2");

#[derive(Clone, Copy)]
struct RoutedTile {
    threads: u32,
    rows: usize,
}

impl std::fmt::Display for RoutedTile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}t-{}r", self.threads, self.rows)
    }
}

const ROUTED_DEFAULT_TILE: RoutedTile = RoutedTile {
    threads: 128,
    rows: 1,
};

#[derive(Clone)]
struct RoutedLaunch {
    input: CubeTensor,
    packed: CubeTensor,
    up: Option<(CubeTensor, u32)>,
    tables: CubeTensor,
    ids: CubeTensor,
    out: CubeTensor,
    format: u32,
    rows: usize,
    cols: usize,
    experts: usize,
    selected: usize,
    expanded: bool,
}

impl RoutedLaunch {
    fn tune_key(&self) -> String {
        let tokens = self.ids.meta.shape()[0].next_power_of_two();
        let up_format = self.up.as_ref().map(|(_, format)| *format);
        format!(
            "{tokens}x{}x{}-experts{}-top{}-format{}-up{up_format:?}-expanded{}",
            self.rows, self.cols, self.experts, self.selected, self.format, self.expanded
        )
    }

    fn launch(&self, tile: RoutedTile) {
        let planes_per_cube = (tile.threads / 32) as usize;
        let tiles = self.ids.meta.num_elements() * self.rows.div_ceil(tile.rows);
        let groups = tiles.div_ceil(planes_per_cube);
        let gx = groups.min(65535);
        let up_format = self.up.as_ref().map_or(self.format, |(_, format)| *format);
        // A plane reuses its activation across adjacent output rows for one
        // route. Tiled and untiled variants keep each dot product's lane order.
        unsafe {
            routed_matmul::launch_unchecked(
                &self.input.client,
                CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1),
                CubeDim::new_1d(tile.threads),
                self.input.clone().into_tensor_arg(),
                self.packed.clone().into_tensor_arg(),
                self.up
                    .as_ref()
                    .map(|(weight, _)| weight.clone().into_tensor_arg())
                    .into(),
                self.tables.clone().into_tensor_arg(),
                self.ids.clone().into_tensor_arg(),
                self.out.clone().into_tensor_arg(),
                self.format,
                up_format,
                self.rows,
                self.cols,
                self.experts,
                self.selected,
                self.expanded,
                planes_per_cube,
                tile.rows,
            );
        }
    }

    fn launch_tuned(self) {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let hardware = &self.input.client.properties().hardware;
        let enabled = *ENABLED.get_or_init(|| {
            std::env::var("BURN_GGUF_PORTABLE_ROUTED_AUTOTUNE").as_deref() != Ok("0")
        });
        if !enabled
            || hardware.plane_size_min != 32
            || hardware.plane_size_max != 32
            || self.out.meta.num_elements() > 65535usize * 65535
        {
            self.launch(ROUTED_DEFAULT_TILE);
            return;
        }
        let max_threads = hardware.max_units_per_cube.min(hardware.max_cube_dim.0);
        let client = self.input.client.clone();
        let id = CubeTuneId::new(&client, &self.input.device);
        let candidates = ROUTED_TUNER.init(&id, move || {
            [1, 2, 4]
                .into_iter()
                .flat_map(|rows| [128, 64, 256, 32].map(|threads| RoutedTile { threads, rows }))
                .filter(|tile| tile.threads <= max_threads)
                .fold(
                    TunableSet::<String, Self, (), RoutedTile>::new_cloning_inputs(Self::tune_key)
                        .with_short_circuit(false),
                    |set, tile| {
                        set.with(Tunable::identified(tile, move |call: Self| {
                            call.launch(tile);
                            Ok::<(), String>(())
                        }))
                    },
                )
        });
        if client.is_capturing() {
            // Decode warms these shapes before planning. Never start a race
            // from inside a capture if a shape lacks a settled winner.
            let tile = ROUTED_TUNER
                .winner_identity(&id, &candidates, &self.tune_key())
                .unwrap_or(ROUTED_DEFAULT_TILE);
            self.launch(tile);
        } else {
            ROUTED_TUNER.execute(&id, &client, candidates, self);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_routed(
    input: CubeTensor,
    packed: CubeTensor,
    up: Option<(CubeTensor, u32)>,
    ids: CubeTensor,
    format: u32,
    rows: usize,
    cols: usize,
    experts: usize,
    selected: usize,
    expanded: bool,
    shape: Shape,
) -> CubeTensor {
    let count = shape.num_elements();
    let out = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape,
        input.client.empty(count * 4),
        DType::F32,
    );
    if count == 0 {
        return out;
    }
    RoutedLaunch {
        tables: tables(&input),
        input,
        packed,
        up,
        ids,
        out: out.clone(),
        format,
        rows,
        cols,
        experts,
        selected,
        expanded,
    }
    .launch_tuned();
    out
}

#[cfg(all(test, feature = "cuda"))]
mod routed_tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn routed_row_tiles_match_single_row_across_expert_tails_cuda() {
        let device = burn_cubecl::CubeDevice::Cuda(Default::default());
        let client = device.client();
        let upload = |shape, dtype, bytes: &[u8]| {
            CubeTensor::new_contiguous(
                client.clone(),
                device.clone(),
                shape,
                client.create_from_slice(bytes),
                dtype,
            )
        };
        let ids = [1i32, 0, -1, 1].map(i32::to_le_bytes).concat();
        let gate: Vec<_> = (0..80)
            .flat_map(|i| ((i % 13) as f32 / 16.0 - 0.25).to_le_bytes())
            .collect();
        let up: Vec<_> = (0..80)
            .flat_map(|i| ((i % 11) as f32 / 8.0 - 0.5).to_le_bytes())
            .collect();
        for expanded in [true, false] {
            let tokens = if expanded { 4 } else { 2 };
            let values: Vec<_> = (0..tokens * 8)
                .flat_map(|i| (i as f32 / 32.0 - 0.25).to_le_bytes())
                .collect();
            let input = upload(Shape::new([tokens, 8]), DType::F32, &values);
            let call = RoutedLaunch {
                tables: tables(&input),
                input,
                packed: upload(Shape::new([gate.len()]), DType::U8, &gate),
                up: (!expanded).then(|| (upload(Shape::new([up.len()]), DType::U8, &up), 0)),
                ids: upload(Shape::new([2, 2]), DType::I32, &ids),
                out: CubeTensor::new_contiguous(
                    client.clone(),
                    device.clone(),
                    Shape::new([2, 2, 5]),
                    client.empty(20 * 4),
                    DType::F32,
                ),
                format: 0,
                rows: 5,
                cols: 8,
                experts: 2,
                selected: 2,
                expanded,
            };
            call.launch(ROUTED_DEFAULT_TILE);
            let expected = client.read_one(call.out.handle.clone()).unwrap();
            for rows in [2, 4] {
                call.launch(RoutedTile { threads: 64, rows });
                let actual = client.read_one(call.out.handle.clone()).unwrap();
                assert_eq!(
                    &actual[..],
                    &expected[..],
                    "tile {rows}, expanded {expanded}"
                );
            }
        }
    }
}

// Convert with 32-bit bit operations: the packed projection API accumulates
// in F32, and an Apple GPU does not need FP64 arithmetic to read F64 weights.
// shift is in 1..=53; the kept quotient fits in u32.
