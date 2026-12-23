use burn::tensor::{DType, Shape};
use burn_cubecl::tensor::CubeTensor;
use cubecl::{CubeDim, client::Client, e4m3};

use super::{THREADS, grid};
use crate::{
    kernel::{
        TENSOR_CORE_ROWS, TENSOR_CORE_TOKENS,
        fp8::{Fp8ProjectionLaunch, matmul_fp8_group, matmul_fp8_prefill, pack_fp8_rows},
    },
    quantized_format::{
        PackedTensor, QuantFormat,
        gguf::{F32, Q4_K, Q6_K, Q6_K_PAIR_ALIGNED_ID, Q6_KPairAligned, Q8_0},
    },
};

const ROW_WARPS: usize = 2;
const TOKEN_WARPS: usize = 2;
const ROW_TILES: usize = 2;
const TOKEN_TILES: usize = 4;
const STAGE_STEPS: usize = 4;

const BLOCK_ROWS: usize = ROW_WARPS * ROW_TILES * TENSOR_CORE_ROWS;
const BLOCK_TOKENS: usize = TOKEN_WARPS * TOKEN_TILES * TENSOR_CORE_TOKENS;

pub(in crate::packed) fn supports(client: &Client, columns: usize) -> bool {
    if !(32..=8192).contains(&columns) || !columns.is_multiple_of(32) {
        return false;
    }
    let properties = client.properties();
    let hardware = &properties.hardware;
    let packing_bytes = columns * size_of::<f32>() + THREADS / 32 * size_of::<f32>();
    let matmul_bytes = STAGE_STEPS * BLOCK_ROWS * 32;
    properties.memory.alignment.is_multiple_of(16)
        && hardware.max_units_per_cube.min(hardware.max_cube_dim.0) as usize >= THREADS
        && hardware.max_shared_memory_size >= packing_bytes.max(matmul_bytes)
        && crate::kernel::supports_matmul_tensor_core_fp8::<e4m3>(client)
}

pub(in crate::packed) fn supports_batch(tokens: usize) -> bool {
    tokens >= BLOCK_TOKENS
}

pub(in crate::packed) fn prepare_weights(
    packed: &CubeTensor,
    format: u32,
    rows: usize,
    columns: usize,
) -> (CubeTensor, CubeTensor) {
    let pack = match format {
        8 => operand::<Q8_0>,
        12 => operand::<Q4_K>,
        14 => operand::<Q6_K>,
        Q6_K_PAIR_ALIGNED_ID => operand::<Q6_KPairAligned>,
        _ => unreachable!("unsupported FP8 source format {format}"),
    };
    pack(packed, true, [rows, columns])
}

fn operand<Q: QuantFormat>(
    tensor: &CubeTensor,
    packed: bool,
    shape: [usize; 2],
) -> (CubeTensor, CubeTensor) {
    let [rows, columns] = shape;
    let client = &tensor.client;
    let empty = |shape: Shape, bytes, dtype| {
        CubeTensor::new_contiguous(
            client.clone(),
            tensor.device.clone(),
            shape,
            client.empty(bytes),
            dtype,
        )
    };
    let codes = empty(Shape::new([rows, columns / 4]), rows * columns, DType::U32);
    let scales = empty(Shape::new([rows, 1]), rows * 4, DType::F32);
    unsafe {
        pack_fp8_rows::launch_unchecked::<Q, e4m3>(
            client,
            grid(rows),
            CubeDim::new_1d(THREADS as u32),
            packed
                .then(|| PackedTensor::<Q>::from_bindings(tensor.clone().into_tensor_arg(), None))
                .into(),
            (!packed).then(|| tensor.clone().into_tensor_arg()).into(),
            codes.clone().into_tensor_arg(),
            scales.clone().into_tensor_arg(),
            columns / 4,
            THREADS,
        );
    }
    (codes, scales)
}

pub(in crate::packed) fn prepare_input(input: &CubeTensor) -> (CubeTensor, CubeTensor) {
    let shape = input.meta.shape();
    operand::<F32>(input, false, [shape[0], shape[1]])
}

fn output(lhs: &CubeTensor, tokens: usize, rows: usize) -> CubeTensor {
    CubeTensor::new_contiguous(
        lhs.client.clone(),
        lhs.device.clone(),
        Shape::new([tokens, rows]),
        lhs.client.empty(tokens * rows * size_of::<f32>()),
        DType::F32,
    )
}

// Full CUDA chunks have enough token tiles to double the output rows
// per warp. Halve the K stage so shared memory per block stays constant.
fn wide_tile(lhs: &CubeTensor, tokens: usize) -> bool {
    tokens >= 1024
        && tokens.is_multiple_of(BLOCK_TOKENS)
        && crate::target::Target::cube(&lhs.device) == crate::target::Target::Cuda
}

pub(in crate::packed) fn matmul_group(
    lhs: CubeTensor,
    lhs_scales: CubeTensor,
    weights: [CubeTensor; 3],
    scales: [CubeTensor; 3],
    include_third: bool,
) -> [CubeTensor; 3] {
    let tokens = lhs.meta.shape()[0];
    let wide = wide_tile(&lhs, tokens);
    let factor = if wide { 2 } else { 1 };
    let columns = lhs.meta.shape()[1] * 4;
    let [first_rows, second_rows, third_rows] = weights.each_ref().map(|rhs| rhs.meta.shape()[0]);
    let rows = [
        first_rows,
        second_rows,
        if include_third { third_rows } else { 0 },
    ];
    let first = output(&lhs, tokens, first_rows);
    let second = output(&lhs, tokens, second_rows);
    let third = if include_third {
        output(&lhs, tokens, third_rows)
    } else {
        second.clone()
    };
    let [first_weights, second_weights, third_weights] = weights;
    let [first_scales, second_scales, third_scales] = scales;
    let bind = |weights: CubeTensor, scales: CubeTensor, out: &CubeTensor| {
        Fp8ProjectionLaunch::new(
            weights.into_tensor_arg(),
            scales.into_tensor_arg(),
            out.clone().into_tensor_arg(),
        )
    };
    let row_tiles = rows
        .into_iter()
        .map(|n| n.div_ceil(BLOCK_ROWS * factor))
        .sum::<usize>();
    unsafe {
        matmul_fp8_group::launch_unchecked::<e4m3>(
            &first.client,
            grid(row_tiles * tokens.div_ceil(BLOCK_TOKENS)),
            CubeDim::new_1d((ROW_WARPS * TOKEN_WARPS * 32) as u32),
            lhs.into_tensor_arg(),
            lhs_scales.into_tensor_arg(),
            bind(first_weights, first_scales, &first),
            bind(second_weights, second_scales, &second),
            include_third
                .then(|| bind(third_weights, third_scales, &third))
                .into(),
            rows,
            columns,
            ROW_WARPS,
            TOKEN_WARPS,
            ROW_TILES * factor,
            TOKEN_TILES,
            STAGE_STEPS / factor,
            wide,
        );
    }
    [first, second, third]
}

pub(in crate::packed) fn matmul(
    lhs: CubeTensor,
    lhs_scales: CubeTensor,
    rhs: CubeTensor,
    rhs_scales: CubeTensor,
) -> CubeTensor {
    let tokens = lhs.meta.shape()[0];
    let wide = wide_tile(&lhs, tokens);
    let factor = if wide { 2 } else { 1 };
    let columns = lhs.meta.shape()[1] * 4;
    let rows = rhs.meta.shape()[0];
    // The default tile launches only eight blocks for 512 tokens and
    // <= 32 outputs. On Ada use one warp per narrow tile and reuse the
    // shared memory budget for a longer K stage.
    let full_ada = !wide
        && tokens.is_multiple_of(BLOCK_TOKENS)
        && lhs.client.properties().identity.fingerprint == "ptx_sm89";
    let (row_warps, token_warps, row_tiles, token_tiles, steps) = if full_ada && rows <= 256 {
        let token_tiles = if rows <= 32 { 1 } else { 2 };
        (1, 1, 1, token_tiles, 8)
    } else {
        (
            ROW_WARPS,
            TOKEN_WARPS,
            ROW_TILES * factor,
            TOKEN_TILES,
            STAGE_STEPS / factor,
        )
    };
    let block_rows = row_warps * row_tiles * TENSOR_CORE_ROWS;
    let block_tokens = token_warps * token_tiles * TENSOR_CORE_TOKENS;
    let out = output(&lhs, tokens, rows);
    unsafe {
        matmul_fp8_prefill::launch_unchecked::<e4m3>(
            &out.client,
            grid(rows.div_ceil(block_rows) * tokens.div_ceil(block_tokens)),
            CubeDim::new_1d((row_warps * token_warps * 32) as u32),
            lhs.into_tensor_arg(),
            rhs.into_tensor_arg(),
            lhs_scales.into_tensor_arg(),
            rhs_scales.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows,
            columns,
            row_warps,
            token_warps,
            row_tiles,
            token_tiles,
            steps,
            wide || full_ada,
        );
    }
    out
}
