//! Row-scaled FP8 packing and tensor-core GEMM for dense prefill.
use super::*;

#[cube(launch_unchecked)]
pub(crate) fn pack_fp8_rows<Q: QuantFormat, T: Fp8Operand>(
    packed: ComptimeOption<&PackedTensor<Q>>,
    input: ComptimeOption<&Tensor<Vector<f32, Const<4>>>>,
    codes: &mut Tensor<u32>,
    scales: &mut Tensor<f32>,
    #[comptime] words: usize,
    #[comptime] threads: usize,
) {
    let row = CUBE_POS as usize;
    if row >= scales.len() {
        terminate!();
    }
    let mut values = Shared::<[Vector<f32, Const<4>>]>::new_slice(words);
    let mut maxima = Shared::<[f32]>::new_slice(comptime!(threads / WARP_SIZE));
    let base = row * words;
    let mut local_max = 0.0f32;
    let mut word = UNIT_POS as usize;
    while word < words {
        let line = if comptime!(packed.is_some()) {
            packed
                .unwrap()
                .dequantize_range_comptime::<f32, 4>((base + word) * FP8_PER_WORD)
        } else {
            input.unwrap()[base + word]
        };
        values[word] = line;
        #[unroll]
        for j in 0..FP8_PER_WORD {
            local_max = f32::max(local_max, f32::abs(line.extract(j)));
        }
        word += threads;
    }
    let maximum = plane_max(local_max);
    if UNIT_POS_PLANE == 0 {
        maxima[PLANE_POS as usize] = maximum;
    }
    sync_cube();
    let mut row_max = 0.0f32;
    #[unroll]
    for plane in 0..comptime!(threads / WARP_SIZE) {
        row_max = f32::max(row_max, maxima[plane]);
    }
    let scale = if row_max > comptime!(f32::MIN_POSITIVE * T::MAX_FINITE) {
        row_max / comptime!(T::MAX_FINITE)
    } else {
        1.0f32
    };
    if UNIT_POS == 0 {
        scales[row] = scale;
    }
    let multiplier = Vector::new(1.0f32 / scale);
    let mut word = UNIT_POS as usize;
    while word < words {
        codes[base + word] = pack_fp8::<T>(values[word] * multiplier);
        word += threads;
    }
}

/// Contract row-scaled FP8 operands with a compile-time tile shape and FP32 accumulation.
#[cube(launch_unchecked)]
pub(crate) fn matmul_fp8_prefill<T: Fp8Operand>(
    lhs: &Tensor<u32>,
    rhs: &Tensor<Vector<u32, Const<4>>>,
    lhs_scales: &Tensor<f32>,
    rhs_scales: &Tensor<f32>,
    out: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] row_warps: usize,
    #[comptime] token_warps: usize,
    #[comptime] row_tiles_per_warp: usize,
    #[comptime] token_tiles_per_warp: usize,
    #[comptime] stage_steps: usize,
    #[comptime] full_tokens: bool,
) {
    let block_rows = comptime!(row_warps * row_tiles_per_warp * TENSOR_CORE_ROWS);
    let block_tokens = comptime!(token_warps * token_tiles_per_warp * TENSOR_CORE_TOKENS);
    let row_tiles = comptime!(rows.div_ceil(block_rows));
    let first_row = (CUBE_POS as usize % row_tiles) * block_rows;
    let first_token = (CUBE_POS as usize / row_tiles) * block_tokens;
    if first_token >= out.len() / rows {
        terminate!();
    }
    let mut stage = Shared::<[u32]>::new_aligned_slice(
        comptime!(stage_steps * block_rows * WORDS_PER_ROW),
        16usize,
    );
    matmul_fp8_tile::<T>(
        lhs,
        rhs,
        lhs_scales,
        rhs_scales,
        out,
        &mut stage,
        first_row,
        first_token,
        rows,
        columns,
        row_warps,
        token_warps,
        row_tiles_per_warp,
        token_tiles_per_warp,
        stage_steps,
        full_tokens,
    );
}

#[derive(CubeType, CubeLaunch)]
pub(crate) struct Fp8Projection {
    pub weights: &'static Tensor<Vector<u32, Const<4>>>,
    pub scales: &'static Tensor<f32>,
    pub output: Tensor<f32>,
}

/// One grid over two or three projections sharing packed activations, with separate outputs.
#[cube(launch_unchecked)]
pub(crate) fn matmul_fp8_group<T: Fp8Operand>(
    lhs: &Tensor<u32>,
    lhs_scales: &Tensor<f32>,
    first: &mut Fp8Projection,
    second: &mut Fp8Projection,
    third: ComptimeOption<&mut Fp8Projection>,
    #[comptime] rows: [usize; 3],
    #[comptime] columns: usize,
    #[comptime] row_warps: usize,
    #[comptime] token_warps: usize,
    #[comptime] row_tiles_per_warp: usize,
    #[comptime] token_tiles_per_warp: usize,
    #[comptime] stage_steps: usize,
    #[comptime] full_tokens: bool,
) {
    let block_rows = comptime!(row_warps * row_tiles_per_warp * TENSOR_CORE_ROWS);
    let block_tokens = comptime!(token_warps * token_tiles_per_warp * TENSOR_CORE_TOKENS);
    let first_tiles = comptime!(rows[0].div_ceil(block_rows));
    let second_tiles = comptime!(rows[1].div_ceil(block_rows));
    let third_tiles = comptime!(rows[2].div_ceil(block_rows));
    let all_tiles = comptime!(first_tiles + second_tiles + third_tiles);
    let tile = CUBE_POS as usize % all_tiles;
    let first_token = CUBE_POS as usize / all_tiles * block_tokens;
    if first_token >= lhs_scales.len() {
        terminate!();
    }
    let mut stage = Shared::<[u32]>::new_aligned_slice(
        comptime!(stage_steps * block_rows * WORDS_PER_ROW),
        16usize,
    );
    if tile < first_tiles {
        matmul_fp8_tile::<T>(
            lhs,
            first.weights,
            lhs_scales,
            first.scales,
            &mut first.output,
            &mut stage,
            tile * block_rows,
            first_token,
            comptime!(rows[0]),
            columns,
            row_warps,
            token_warps,
            row_tiles_per_warp,
            token_tiles_per_warp,
            stage_steps,
            full_tokens,
        );
    } else if tile < comptime!(first_tiles + second_tiles) {
        matmul_fp8_tile::<T>(
            lhs,
            second.weights,
            lhs_scales,
            second.scales,
            &mut second.output,
            &mut stage,
            (tile - first_tiles) * block_rows,
            first_token,
            comptime!(rows[1]),
            columns,
            row_warps,
            token_warps,
            row_tiles_per_warp,
            token_tiles_per_warp,
            stage_steps,
            full_tokens,
        );
    } else if comptime!(third.is_some()) {
        let third = third.unwrap();
        matmul_fp8_tile::<T>(
            lhs,
            third.weights,
            lhs_scales,
            third.scales,
            &mut third.output,
            &mut stage,
            (tile - comptime!(first_tiles + second_tiles)) * block_rows,
            first_token,
            comptime!(rows[2]),
            columns,
            row_warps,
            token_warps,
            row_tiles_per_warp,
            token_tiles_per_warp,
            stage_steps,
            full_tokens,
        );
    }
}

#[cube]
fn matmul_fp8_tile<T: Fp8Operand>(
    lhs: &Tensor<u32>,
    rhs: &Tensor<Vector<u32, Const<4>>>,
    lhs_scales: &Tensor<f32>,
    rhs_scales: &Tensor<f32>,
    out: &mut Tensor<f32>,
    stage: &mut Shared<[u32]>,
    first_row: usize,
    first_token: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] row_warps: usize,
    #[comptime] token_warps: usize,
    #[comptime] row_tiles_per_warp: usize,
    #[comptime] token_tiles_per_warp: usize,
    #[comptime] stage_steps: usize,
    #[comptime] full_tokens: bool,
) {
    let tokens = out.len() / rows;
    let warps = comptime!(row_warps * token_warps);
    let block_rows = comptime!(row_warps * row_tiles_per_warp * TENSOR_CORE_ROWS);
    let lane = UNIT_POS_PLANE;
    let warp_row = (PLANE_POS as usize % row_warps) * row_tiles_per_warp * TENSOR_CORE_ROWS;
    let warp_token = (PLANE_POS as usize / row_warps) * token_tiles_per_warp * TENSOR_CORE_TOKENS;
    let mma = MmaDefinition::<T, T, f32>::new(TENSOR_CORE_ROWS, TENSOR_CORE_TOKENS, K_TILE);
    let lines_per_row = comptime!(WORDS_PER_ROW / 4);
    let lines_per_step = comptime!(block_rows * lines_per_row);
    let stage_lines = comptime!(stage_steps * lines_per_step);
    let mut weights = Array::<Vector<T, Const<4>>>::new(4usize);
    let mut activations = Array::<Vector<T, Const<4>>>::new(comptime!(2 * token_tiles_per_warp));
    let mut accum = Array::<Vector<f32, Const<1>>>::new(comptime!(
        4 * row_tiles_per_warp * token_tiles_per_warp
    ));
    #[unroll]
    for i in 0..comptime!(4 * row_tiles_per_warp * token_tiles_per_warp) {
        accum[i] = Vector::new(0.0f32);
    }
    let mut first_column = 0usize;
    while first_column < columns {
        let mut line = UNIT_POS as usize;
        while line < stage_lines {
            let step = line / lines_per_step;
            let within = line % lines_per_step;
            let column = first_column + step * K_TILE;
            let row = first_row + within / lines_per_row;
            let mut codes = Vector::<u32, Const<4>>::new(0u32);
            if (comptime!(rows.is_multiple_of(block_rows)) || row < rows)
                && (comptime!(columns.is_multiple_of(stage_steps * K_TILE)) || column < columns)
            {
                codes = rhs[(row * columns + column) / 16 + within % lines_per_row];
            }
            #[unroll]
            for j in 0..4 {
                stage[line * 4 + j] = codes.extract(j);
            }
            line += warps * WARP_SIZE;
        }
        sync_cube();
        #[unroll(full_tokens)]
        for step in 0usize..stage_steps {
            let column = first_column + step * K_TILE;
            if comptime!(columns.is_multiple_of(stage_steps * K_TILE)) || column < columns {
                #[unroll]
                for t in 0..token_tiles_per_warp {
                    #[unroll]
                    for i in 0..2 {
                        let (k, token) = mma.position_of_nth(lane, i as u32 * 4, MatrixIdent::B);
                        let token =
                            first_token + warp_token + t * TENSOR_CORE_TOKENS + token as usize;
                        let mut codes = 0u32;
                        if comptime!(full_tokens) || token < tokens {
                            codes = lhs[(token * columns + column + k as usize) / FP8_PER_WORD];
                        }
                        activations[t * 2 + i] = Vector::reinterpret(codes);
                    }
                }
                #[unroll]
                for r in 0..row_tiles_per_warp {
                    let start = step * lines_per_step * 4
                        + (warp_row + r * TENSOR_CORE_ROWS + lane as usize % 16) * WORDS_PER_ROW
                        + lane as usize / 16 * 4;
                    let words = mma.load_matrix_with_form::<u32, Const<1>>(
                        &stage[start..start + 4],
                        LdMatrixForm::M8N8B16,
                        4usize,
                        false,
                    );
                    #[unroll]
                    for i in 0..4 {
                        weights[i] = Vector::reinterpret(words[i].extract(0usize));
                    }
                    #[unroll]
                    for t in 0..token_tiles_per_warp {
                        let ab = t * 2;
                        let cd = (r * token_tiles_per_warp + t) * 4;
                        let mut b = Array::<Vector<T, Const<4>>>::new(2usize);
                        let mut c = Array::<Vector<f32, Const<1>>>::new(4usize);
                        #[unroll]
                        for i in 0..2 {
                            b[i] = activations[ab + i];
                        }
                        #[unroll]
                        for i in 0..4 {
                            c[i] = accum[cd + i];
                        }
                        mma.execute_inplace(&weights, &b, &mut c);
                        #[unroll]
                        for i in 0..4 {
                            accum[cd + i] = c[i];
                        }
                    }
                }
            }
        }
        sync_cube();
        first_column += stage_steps * K_TILE;
    }

    #[unroll]
    for r in 0..row_tiles_per_warp {
        #[unroll]
        for t in 0..token_tiles_per_warp {
            #[unroll]
            for i in 0..4 {
                let (row, token) = mma.position_of_nth(lane, i as u32, MatrixIdent::Accumulator);
                let row = first_row + warp_row + r * TENSOR_CORE_ROWS + row as usize;
                let token = first_token + warp_token + t * TENSOR_CORE_TOKENS + token as usize;
                if (comptime!(rows.is_multiple_of(block_rows)) || row < rows)
                    && (comptime!(full_tokens) || token < tokens)
                {
                    let scale = lhs_scales[token] * rhs_scales[row];
                    out[token * rows + row] =
                        accum[(r * token_tiles_per_warp + t) * 4 + i].extract(0usize) * scale;
                }
            }
        }
    }
}
