//! Block-scaled integer MMA over affine packed weights.
use crate::quantized_format::gguf::block_dot::{DotWord, Int8MmaFormat};
use cmma::MmaDefinition;
use cubecl::prelude::barrier::{Barrier, copy_async};
use cubecl::{client::Client, ir::features::MmaConfig, prelude::*};

pub(crate) const ROWS: usize = 16;
pub(crate) const TOKENS: usize = 8;
pub(crate) const ACTIVATION_WORDS: usize = 10;
pub(crate) const STAGE_ALIGNMENT: usize = 16;
const ACTIVATION_GROUPS_PER_BLOCK: usize = 256 / 32;
// Move adjacent token rows to different shared-memory banks while preserving
// the 16-byte alignment required by asynchronous copies and scale loads.
const ACTIVATION_STAGE_PAD_WORDS: usize = 8;
pub(crate) const ACTIVATION_STAGE_ROW_WORDS: usize =
    ACTIVATION_GROUPS_PER_BLOCK * ACTIVATION_WORDS + ACTIVATION_STAGE_PAD_WORDS;
const ACTIVATION_PAIR_WORDS: usize = 2 * ACTIVATION_WORDS;
const ACTIVATION_CODE_WORDS: usize = ACTIVATION_WORDS - 2;
pub(crate) const ACTIVATION_PACK_VALUES_PER_LANE: usize = 4;
const ACTIVATION_PACK_LANES: usize = 32 / ACTIVATION_PACK_VALUES_PER_LANE;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum Int8Staging {
    Direct,
    Weights { blocks: usize, asynchronous: bool },
    Activations,
}

pub(crate) fn supports(client: &Client) -> bool {
    client.features().matmul.mma.contains(&MmaConfig {
        a_type: i8::cube_type(),
        b_type: i8::cube_type(),
        cd_type: i32::cube_type(),
        m: 16,
        n: 8,
        k: 32,
    })
}

#[cube(launch_unchecked)]
pub(crate) fn pack_activations(
    input: &Tensor<f32>,
    packed: &mut Tensor<u32>,
    #[comptime] padded: bool,
    #[comptime] vectorized: bool,
) {
    let group = ABSOLUTE_POS as usize / ACTIVATION_PACK_LANES;
    if group >= packed.len() / ACTIVATION_WORDS {
        terminate!();
    }
    // The final packed row supplies zero codes and scales for a partial tile.
    if comptime!(padded) && group >= input.len() / 32 {
        pack_activation_group(Vector::new(0.0f32), packed, group);
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize % ACTIVATION_PACK_LANES;
    let word_idx = group * ACTIVATION_PACK_LANES + lane;
    let mut values = Vector::<f32, Const<4>>::new(0.0f32);
    if comptime!(vectorized) {
        values = input
            .as_slice()
            .as_vectorized()
            .with_vector_size::<Const<4>>()[word_idx];
    } else {
        #[unroll]
        for i in 0usize..ACTIVATION_PACK_VALUES_PER_LANE {
            values.insert(i, input[word_idx * ACTIVATION_PACK_VALUES_PER_LANE + i]);
        }
    }
    pack_activation_group(values, packed, group);
}

#[cube]
fn pack_activation_group(values: Vector<f32, Const<4>>, packed: &mut Tensor<u32>, group: usize) {
    let lane = UNIT_POS_PLANE as usize % ACTIVATION_PACK_LANES;
    // Interleave corresponding code words from the two groups used by each tile.
    let pair_base = group / 2 * ACTIVATION_PAIR_WORDS;
    let group_in_pair = group % 2;
    let code_base = pair_base + group_in_pair;
    let metadata = pair_base + 2 * ACTIVATION_CODE_WORDS + group_in_pair * 2;
    let mut maximum = 0.0f32;
    #[unroll]
    for i in 0usize..ACTIVATION_PACK_VALUES_PER_LANE {
        let magnitude = values.extract(i).abs();
        maximum = max(
            maximum,
            select(magnitude <= f32::MAX, magnitude, f32::INFINITY),
        );
    }
    #[unroll]
    for bit in 0u32..comptime!(ACTIVATION_PACK_LANES.ilog2()) {
        maximum = max(maximum, plane_shuffle_xor(maximum, 1u32 << bit));
    }
    let finite = maximum <= f32::MAX;
    let scale = maximum / 127.0f32;
    let mut word = 0u32;
    let mut sum = 0i32;
    if finite && scale > 0.0f32 {
        #[unroll]
        for i in 0usize..ACTIVATION_PACK_VALUES_PER_LANE {
            let value = (values.extract(i) / scale).clamp(-127.0f32, 127.0f32);
            // At 1.5 * 2^23 adjacent FP32 values differ by one. Addition
            // rounds the signed offset to nearest even and leaves it in the bits.
            let bias = 12_582_912.0f32;
            let code = i32::reinterpret(value + bias) - i32::reinterpret(bias);
            sum += code;
            word |= (u32::cast_from(code) & 255u32) << u32::cast_from(8 * i);
        }
    }
    #[unroll]
    for bit in 0u32..comptime!(ACTIVATION_PACK_LANES.ilog2()) {
        sum += plane_shuffle_xor(sum, 1u32 << bit);
    }
    // One MMA lane reads the corresponding words from both 16-code
    // halves of both groups. Keep those four words in one aligned vector.
    packed[code_base + (lane % 4) * 4 + (lane / 4) * 2] = word;
    if lane == 0 {
        packed[metadata] = u32::reinterpret(select(finite, scale, f32::NAN));
        // Each sum is bounded by 32 * 127 and exactly representable.
        // Convert once here instead of in every consuming output tile.
        packed[metadata + 1] = u32::reinterpret(f32::cast_from(sum));
    }
}

#[cube]
fn read_row(
    routes: ComptimeOption<&Tensor<i32>>,
    order: usize,
    token: usize,
    #[comptime] divisor: usize,
) -> usize {
    if comptime!(routes.is_some()) {
        usize::cast_from(routes.unwrap()[order + token]) / divisor
    } else {
        token
    }
}

#[cube]
fn row_words<Q: Int8MmaFormat>(
    weights: &[u32],
    row_base: usize,
    row: usize,
    block_index: usize,
    #[comptime] pair: usize,
    quartet: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
) -> (DotWord, DotWord, DotWord, DotWord) {
    let mut codes = Array::<u32>::new(4usize);
    let mut scale = Array::<f32>::new(4usize);
    let mut bias = Array::<f32>::new(2usize);
    #[unroll]
    for i in 0usize..4 {
        codes[i] = 0u32;
        scale[i] = 0.0f32;
        if comptime!(i < 2) {
            bias[i] = 0.0f32;
        }
    }
    if comptime!(rows.is_multiple_of(ROWS)) || row < rows {
        let block = row_base + row * (columns / 256) + block_index;
        let (low, high) = Q::read_pair(weights, block, pair, quartet);
        codes[0] = low.codes;
        codes[1] = high.codes;
        scale[0] = low.scale;
        scale[1] = high.scale;
        bias[0] = low.bias;
        bias[1] = high.bias;
        let (low, high) = Q::read_pair(weights, block, pair, quartet + 4);
        codes[2] = low.codes;
        codes[3] = high.codes;
        scale[2] = low.scale;
        scale[3] = high.scale;
    }
    (
        DotWord {
            codes: codes[0],
            scale: scale[0],
            bias: bias[0],
        },
        DotWord {
            codes: codes[1],
            scale: scale[1],
            bias: bias[1],
        },
        DotWord {
            codes: codes[2],
            scale: scale[2],
            bias: bias[0],
        },
        DotWord {
            codes: codes[3],
            scale: scale[3],
            bias: bias[1],
        },
    )
}

#[cube]
fn activation_pair(
    input: &[u32],
    start: usize,
    pair: usize,
    quartet: usize,
    active: bool,
    #[comptime] padded: bool,
    #[comptime] stage_input: bool,
) -> (u32, u32, u32, u32) {
    let mut a = 0u32;
    let mut b = 0u32;
    let mut c = 0u32;
    let mut d = 0u32;
    if comptime!(padded) || active {
        let vectors = input.as_vectorized().with_vector_size::<Const<4>>();
        let mut offset = (start / 2 + pair) * (ACTIVATION_PAIR_WORDS / 4) + quartet;
        if comptime!(stage_input) {
            offset += start / ACTIVATION_GROUPS_PER_BLOCK * (ACTIVATION_STAGE_PAD_WORDS / 4);
        }
        let codes = vectors[offset];
        a = codes.extract(0usize);
        b = codes.extract(2usize);
        c = codes.extract(1usize);
        d = codes.extract(3usize);
    }
    (a, b, c, d)
}

#[cube]
fn activation_affine_pair(
    input: &[u32],
    row: usize,
    pair: usize,
    active: bool,
    #[comptime] padded: bool,
    #[comptime] stage_input: bool,
) -> (f32, f32, f32, f32) {
    let mut scale0 = 0.0f32;
    let mut sum0 = 0.0f32;
    let mut scale1 = 0.0f32;
    let mut sum1 = 0.0f32;
    if comptime!(padded) || active {
        let vectors = input.as_vectorized().with_vector_size::<Const<4>>();
        let mut offset = (row / 2 + pair) * (ACTIVATION_PAIR_WORDS / 4) + ACTIVATION_CODE_WORDS / 2;
        if comptime!(stage_input) {
            offset += row / ACTIVATION_GROUPS_PER_BLOCK * (ACTIVATION_STAGE_PAD_WORDS / 4);
        }
        let metadata = vectors[offset];
        scale0 = f32::reinterpret(metadata.extract(0usize));
        sum0 = f32::reinterpret(metadata.extract(1usize));
        scale1 = f32::reinterpret(metadata.extract(2usize));
        sum1 = f32::reinterpret(metadata.extract(3usize));
    }
    (scale0, sum0, scale1, sum1)
}

#[derive(CubeType)]
struct WeightPair {
    lo: Array<Vector<i8, Const<4>>>,
    hi: Array<Vector<i8, Const<4>>>,
    scale: Array<f32>,
    bias: Array<f32>,
    upper_scale: Array<f32>,
}

#[cube]
fn read_weight_pair<Q: Int8MmaFormat>(
    weights: &[u32],
    row_base: usize,
    row: usize,
    block_index: usize,
    #[comptime] pair: usize,
    quartet: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
) -> WeightPair {
    let (a0, a1, a2, a3) = row_words::<Q>(
        weights,
        row_base,
        row,
        block_index,
        pair,
        quartet,
        rows,
        columns,
    );
    let (b0, b1, b2, b3) = row_words::<Q>(
        weights,
        row_base,
        row + 8,
        block_index,
        pair,
        quartet,
        rows,
        columns,
    );
    let mut lo = Array::<Vector<i8, Const<4>>>::new(4usize);
    let mut hi = Array::<Vector<i8, Const<4>>>::new(4usize);
    let mut scale = Array::<f32>::new(4usize);
    let mut bias = Array::<f32>::new(4usize);
    lo[0] = Vector::reinterpret(a0.codes);
    lo[1] = Vector::reinterpret(b0.codes);
    lo[2] = Vector::reinterpret(a2.codes);
    lo[3] = Vector::reinterpret(b2.codes);
    hi[0] = Vector::reinterpret(a1.codes);
    hi[1] = Vector::reinterpret(b1.codes);
    hi[2] = Vector::reinterpret(a3.codes);
    hi[3] = Vector::reinterpret(b3.codes);
    scale[0] = a0.scale;
    scale[1] = b0.scale;
    scale[2] = a1.scale;
    scale[3] = b1.scale;
    bias[0] = a0.bias;
    bias[1] = b0.bias;
    bias[2] = a1.bias;
    bias[3] = b1.bias;
    let mut upper_scale = Array::<f32>::new(4usize);
    if comptime!(Q::SCALE_GROUP == 16) {
        upper_scale[0] = a2.scale;
        upper_scale[1] = b2.scale;
        upper_scale[2] = a3.scale;
        upper_scale[3] = b3.scale;
    }
    WeightPair {
        lo,
        hi,
        scale,
        bias,
        upper_scale,
    }
}

#[cube]
fn dot_group<Q: Int8MmaFormat>(
    mma: &MmaDefinition<i8, i8, i32>,
    a: &Array<Vector<i8, Const<4>>>,
    b: &Array<Vector<i8, Const<4>>>,
    weights: &WeightPair,
    scales: &Array<f32>,
    sums: &Array<f32>,
    result: &mut Array<f32>,
    #[comptime] group: usize,
    #[comptime] tile: usize,
    #[comptime] narrow: bool,
) {
    let mut c = Array::<Vector<i32, Const<1>>>::new(4usize);
    #[unroll]
    for i in 0usize..4 {
        c[i] = Vector::new(0i32);
    }
    if comptime!(Q::SCALE_GROUP == 16) {
        // Each 16-column half has a different scale. With K16 the MMA
        // consumes exactly that half. K32 needs zeros in the other half.
        let words = comptime!(if narrow { 1usize } else { 2usize });
        let shift = comptime!((128u32 - Q::ZERO_POINT) * 0x01010101);
        let mut upper = Array::<Vector<i32, Const<1>>>::new(4usize);
        #[unroll]
        for i in 0usize..4 {
            upper[i] = Vector::new(0i32);
        }
        #[unroll]
        for half in 0usize..2 {
            let mut codes = Array::<Vector<i8, Const<4>>>::new(comptime!(2 * words));
            #[unroll]
            for i in 0usize..comptime!(2 * words) {
                codes[i] = if comptime!(narrow || i / 2 == half) {
                    let word = u32::reinterpret(a[half * 2 + i % 2]);
                    Vector::reinterpret((word + shift) ^ 0x80808080u32)
                } else {
                    Vector::new(0i8)
                };
            }
            let mut input = Array::<Vector<i8, Const<4>>>::new(words);
            #[unroll]
            for i in 0usize..words {
                input[i] = b[comptime!(if narrow { half } else { i })];
            }
            if comptime!(half == 0) {
                mma.execute_inplace(&codes, &input, &mut c);
            } else {
                mma.execute_inplace(&codes, &input, &mut upper);
            }
        }
        #[unroll]
        for i in 0usize..4 {
            let row = group * 2 + i / 2;
            let lo = f32::cast_from(c[i].extract(0usize));
            let hi = f32::cast_from(upper[i].extract(0usize));
            result[tile * 4 + i] += scales[group * 2 + i % 2]
                * (lo * weights.scale[row] + hi * weights.upper_scale[row]);
        }
    } else {
        mma.execute_inplace(a, b, &mut c);
        #[unroll]
        for i in 0usize..4 {
            let w = weights.scale[group * 2 + i / 2];
            let m = weights.bias[group * 2 + i / 2];
            let dot = f32::cast_from(c[i].extract(0usize));
            let at = group * 2 + i % 2;
            result[tile * 4 + i] += scales[at] * (dot * w + sums[at] * m);
        }
    }
}

#[derive(CubeType)]
struct RouteTile {
    read: Array<usize>,
    out0: Array<usize>,
    out1: Array<usize>,
}

#[cube]
fn input_offset(
    routes: ComptimeOption<&Tensor<i32>>,
    order: usize,
    token: usize,
    end: usize,
    padding: usize,
    #[comptime] divisor: usize,
    #[comptime] columns: usize,
) -> usize {
    let mut offset = padding;
    if token < end {
        offset = read_row(routes, order, token, divisor) * (columns / 32);
    }
    offset
}

#[cube]
fn copy_tile_words(
    source: &Tensor<u32>,
    stage: &mut [u32],
    first_block: usize,
    first_row: usize,
    last_row: ComptimeOption<usize>,
    #[comptime] columns: usize,
    #[comptime] blocks_per_stage: usize,
    #[comptime] block_words: usize,
    #[comptime] pad_words: usize,
    #[comptime] asynchronous: bool,
) {
    let source = source
        .as_slice()
        .as_vectorized()
        .with_vector_size::<Const<4>>();
    let target = stage.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    let block_vectors = comptime!(block_words / 4);
    let vector_pitch = comptime!(block_vectors * blocks_per_stage);
    let pad_vectors = comptime!(pad_words / 4);
    let vectors = target.len() / comptime!(vector_pitch + pad_vectors) * vector_pitch;
    for i in range_stepped(UNIT_POS as usize, vectors, CUBE_DIM as usize) {
        let stage_row = i / vector_pitch;
        let dst = i + stage_row * pad_vectors;
        let mut row = first_row + stage_row;
        if comptime!(last_row.is_some()) {
            row = row.min(last_row.unwrap());
        }
        let src = (first_block + row * (columns / 256)) * block_vectors + i % vector_pitch;
        if comptime!(asynchronous) {
            copy_async(&source[src..src + 1], &mut target[dst..dst + 1], 4u32);
        } else {
            target[dst] = source[src];
        }
    }
}

#[cube]
fn stage_gate_up(
    weights: &Tensor<u32>,
    up: &Tensor<u32>,
    stage: &mut [u32],
    weight_block: usize,
    first_row: usize,
    #[comptime] columns: usize,
    #[comptime] blocks_per_stage: usize,
    #[comptime] block_words: usize,
    #[comptime] asynchronous: bool,
) {
    let end = stage.len();
    let middle = end / 2;
    copy_tile_words(
        weights,
        &mut stage[0..middle],
        weight_block,
        first_row,
        ComptimeOption::new_None(),
        columns,
        blocks_per_stage,
        block_words,
        0usize,
        asynchronous,
    );
    copy_tile_words(
        up,
        &mut stage[middle..end],
        weight_block,
        first_row,
        ComptimeOption::new_None(),
        columns,
        blocks_per_stage,
        block_words,
        0usize,
        asynchronous,
    );
}

#[cube]
fn prefetch_stage(
    input: &Tensor<u32>,
    weights: &Tensor<u32>,
    up: ComptimeOption<&Tensor<u32>>,
    stage: &mut [u32],
    block: usize,
    weight_base: usize,
    first_row: usize,
    first_token: usize,
    end: usize,
    #[comptime] columns: usize,
    #[comptime] blocks_per_stage: usize,
    #[comptime] block_words: usize,
    #[comptime] stage_input: bool,
) {
    if comptime!(stage_input) {
        // Clamp masked slots to a readable row, including the padding row
        // at the end of the activation buffer.
        copy_tile_words(
            input,
            stage,
            block,
            first_token,
            ComptimeOption::Some(end),
            columns,
            blocks_per_stage,
            comptime!(ACTIVATION_GROUPS_PER_BLOCK * ACTIVATION_WORDS),
            ACTIVATION_STAGE_PAD_WORDS,
            true,
        );
    } else {
        stage_gate_up(
            weights,
            up.unwrap(),
            stage,
            weight_base + block,
            first_row,
            columns,
            blocks_per_stage,
            block_words,
            true,
        );
    }
}

/// Warp-register matmul for packed K-quant weights. A scheduled expert group
/// supplies ordered route IDs. When requested, gate/up writes its temporary
/// activations in schedule order and down reads them in that order.
#[cube(launch_unchecked)]
pub(crate) fn matmul<Q: Int8MmaFormat>(
    input: &Tensor<u32>,
    weights: &Tensor<u32>,
    up: ComptimeOption<&Tensor<u32>>,
    routes: ComptimeOption<&Tensor<i32>>,
    output: &mut Tensor<u32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] experts: usize,
    #[comptime] divisor: usize,
    #[comptime] row_warps: usize,
    #[comptime] token_warps: usize,
    #[comptime] tiles_per_warp: usize,
    #[comptime] padded: bool,
    #[comptime] staging: Int8Staging,
    #[comptime] ordered_intermediate: bool,
    #[comptime] packed_output: bool,
    #[comptime] compute_padded_tiles: bool,
    #[comptime] narrow: bool,
) {
    comptime!(assert!(!compute_padded_tiles || (padded && packed_output)));
    let staged_weights = comptime!(matches!(staging, Int8Staging::Weights { .. }));
    let stage_input = comptime!(matches!(staging, Int8Staging::Activations));
    let async_stage = comptime!(matches!(
        staging,
        Int8Staging::Weights {
            asynchronous: true,
            ..
        } | Int8Staging::Activations
    ));
    let blocks_per_stage = comptime!(match staging {
        Int8Staging::Weights { blocks, .. } => blocks,
        _ => 1,
    });
    let block_rows = comptime!(ROWS * row_warps);
    comptime!(assert!(columns.is_multiple_of(256 * blocks_per_stage)));
    comptime!(assert!(
        !ordered_intermediate || (routes.is_some() && (up.is_some() || divisor == 1))
    ));
    // Cooperative loads require every warp in a block to reach both barriers.
    comptime!(assert!(
        !(staged_weights || stage_input) || (token_warps == 1 && rows.is_multiple_of(block_rows))
    ));
    comptime!(assert!(
        !stage_input || (padded && (routes.is_none() || (ordered_intermediate && up.is_none())))
    ));
    comptime!(assert!(
        !staged_weights || (routes.is_some() && up.is_some())
    ));
    let tiles = comptime!(rows.div_ceil(block_rows));
    let group_tile = CUBE_POS / tiles;
    let row_warp = PLANE_POS as usize % row_warps;
    let token_warp = PLANE_POS as usize / row_warps;
    let block_first_row = CUBE_POS % tiles * block_rows;
    let first_row = block_first_row + row_warp * ROWS;
    if !comptime!(rows.is_multiple_of(ROWS * row_warps)) && first_row >= rows {
        terminate!();
    }

    let cube_tokens = comptime!(token_warps * TOKENS * tiles_per_warp);
    let mut first = group_tile * cube_tokens;
    comptime!(assert!(
        !packed_output
            || (padded
                && ordered_intermediate
                && up.is_some()
                && token_warps == 1
                && block_rows == 32
                && rows.is_multiple_of(256))
    ));
    let output_rows = if comptime!(packed_output) {
        let words = comptime!(rows / 32 * ACTIVATION_WORDS);
        if CUBE_POS == 0 {
            let padding = output.len() - words;
            for offset in range_stepped(UNIT_POS as usize, words, CUBE_DIM as usize) {
                output[padding + offset] = 0u32;
            }
        }
        output.len() / words - 1
    } else {
        output.len() / rows
    };
    let mut end = output_rows;
    let mut expert = 0usize;
    let mut order = 0usize;
    if comptime!(routes.is_some()) {
        let schedule = routes.unwrap();
        let group = group_tile;
        if group >= usize::cast_from(schedule[0]) {
            terminate!();
        }
        expert = usize::cast_from(schedule[1 + 3 * group]);
        first = usize::cast_from(schedule[2 + 3 * group]);
        let group_end = first + usize::cast_from(schedule[3 + 3 * group]);
        end = usize::min(group_end, first + cube_tokens);
        order = schedule.len() - output_rows;
    }
    let first = first + token_warp * comptime!(TOKENS * tiles_per_warp);
    if first >= end {
        terminate!();
    }
    // Four lanes share two output rows, at row and row + 8, and own
    // adjacent output tokens within each m16n8k32 tile.
    let lane = UNIT_POS_PLANE as usize;
    let row = first_row + lane / 4;
    let out_base = first + (lane % 4) * 2;
    let in_base = first + lane / 4;
    let quartet = lane % 4;
    let valid_expert = comptime!(routes.is_none()) || expert < experts;

    let mut tile = RouteTile {
        read: Array::<usize>::new(tiles_per_warp),
        out0: Array::<usize>::new(tiles_per_warp),
        out1: Array::<usize>::new(tiles_per_warp),
    };
    let padding = if comptime!(padded) {
        input.len() / ACTIVATION_WORDS - columns / 32
    } else {
        0usize.runtime()
    };
    let input_routes = if comptime!(ordered_intermediate && up.is_none()) {
        ComptimeOption::new_None()
    } else {
        routes
    };
    #[unroll]
    for t in 0..tiles_per_warp {
        let offset = t * TOKENS;
        if comptime!(stage_input) {
            tile.read[t] = (in_base + offset - first) * ACTIVATION_GROUPS_PER_BLOCK;
            tile.out0[t] = (out_base + offset - first) * ACTIVATION_GROUPS_PER_BLOCK;
            tile.out1[t] = tile.out0[t] + ACTIVATION_GROUPS_PER_BLOCK;
        } else {
            tile.read[t] = input_offset(
                input_routes,
                order,
                in_base + offset,
                end,
                padding,
                divisor,
                columns,
            );
            tile.out0[t] = input_offset(
                input_routes,
                order,
                out_base + offset,
                end,
                padding,
                divisor,
                columns,
            );
            tile.out1[t] = input_offset(
                input_routes,
                order,
                out_base + offset + 1,
                end,
                padding,
                divisor,
                columns,
            );
        }
    }

    let fragment_elements = comptime!(tiles_per_warp * 4);
    let mut result = Array::<f32>::new(fragment_elements);
    let mut up_result = Array::<f32>::new(fragment_elements);
    #[unroll]
    for i in 0..fragment_elements {
        result[i] = 0.0f32;
        if comptime!(up.is_some()) {
            up_result[i] = 0.0f32;
        }
    }

    // Unroll the pairs so scale extraction uses immediate shifts. Each
    // decoded weight fragment is reused by all token tiles in the warp.
    let block_words = comptime!(Q::ALIGNED_BLOCK_WORDS.unwrap_or_default());
    let words_per_projection = comptime!(block_rows * blocks_per_stage * block_words);
    let stage_words = comptime!(if stage_input {
        cube_tokens * ACTIVATION_STAGE_ROW_WORDS
    } else {
        words_per_projection * 2
    });
    let weight_words = comptime!(if async_stage {
        stage_words * 2
    } else if staged_weights {
        stage_words
    } else {
        1
    });
    let shared_words = comptime!(if packed_output {
        weight_words.max(cube_tokens * block_rows)
    } else {
        weight_words
    });
    let mut stage = Shared::<[u32]>::new_aligned_slice(shared_words, STAGE_ALIGNMENT);
    if valid_expert {
        let mma = MmaDefinition::<i8, i8, i32>::new(
            16usize,
            8usize,
            comptime!(if narrow { 16usize } else { 32usize }),
        );
        let weight_base = expert * comptime!(rows * (columns / 256));
        let barrier: ComptimeOption<Shared<Barrier>> = if comptime!(async_stage) {
            ComptimeOption::Some(Barrier::shared(CUBE_DIM, UNIT_POS == 0))
        } else {
            ComptimeOption::new_None()
        };
        if comptime!(async_stage) {
            prefetch_stage(
                input,
                weights,
                up,
                &mut stage[0..stage_words],
                0usize,
                weight_base,
                block_first_row,
                first,
                end,
                columns,
                blocks_per_stage,
                block_words,
                stage_input,
            );
            barrier.as_ref().unwrap().commit_copy_async();
            barrier.as_ref().unwrap().arrive_and_wait();
        }
        // The K16 down path has exactly three activation blocks.
        #[unroll(narrow)]
        for k_stage in 0usize..comptime!(columns / (256 * blocks_per_stage)) {
            let first_block = k_stage * blocks_per_stage;
            let more = first_block + blocks_per_stage < comptime!(columns / 256);
            let offset = if comptime!(async_stage) {
                k_stage % 2 * stage_words
            } else {
                0usize.runtime()
            };
            if comptime!(async_stage) {
                if more {
                    // Overlap the next copies with MMA reads from the other buffer.
                    let next = stage_words - offset;
                    prefetch_stage(
                        input,
                        weights,
                        up,
                        &mut stage[next..next + stage_words],
                        first_block + blocks_per_stage,
                        weight_base,
                        block_first_row,
                        first,
                        end,
                        columns,
                        blocks_per_stage,
                        block_words,
                        stage_input,
                    );
                    barrier.as_ref().unwrap().commit_copy_async();
                }
            } else if comptime!(staged_weights) {
                stage_gate_up(
                    weights,
                    up.unwrap(),
                    &mut stage[0..stage_words],
                    weight_base + first_block,
                    block_first_row,
                    columns,
                    blocks_per_stage,
                    block_words,
                    false,
                );
                sync_cube();
            }
            let activation_words = if comptime!(stage_input) {
                &stage[offset..offset + stage_words]
            } else {
                input.as_slice()
            };
            let gate_words = if comptime!(staged_weights) {
                &stage[offset..offset + words_per_projection]
            } else {
                weights.as_slice()
            };
            let up_words = if comptime!(staged_weights) {
                &stage[offset + words_per_projection..offset + stage_words]
            } else if comptime!(up.is_some()) {
                up.unwrap().as_slice()
            } else {
                weights.as_slice()
            };
            let tile_base = if comptime!(staged_weights) {
                0usize.runtime()
            } else {
                weight_base
            };
            let tile_row = if comptime!(staged_weights) {
                row_warp * ROWS + lane / 4
            } else {
                row
            };
            let tile_rows = comptime!(if staged_weights { block_rows } else { rows });
            let tile_columns = comptime!(if staged_weights {
                256 * blocks_per_stage
            } else {
                columns
            });
            for block_in_stage in 0usize..blocks_per_stage {
                let block_index = first_block + block_in_stage;
                let tile_block = if comptime!(staged_weights) {
                    block_in_stage
                } else {
                    block_index
                };
                #[unroll]
                for pair_in_block in 0usize..4 {
                    let pair = if comptime!(stage_input) {
                        pair_in_block.runtime()
                    } else {
                        block_index * 4 + pair_in_block
                    };
                    let gate = read_weight_pair::<Q>(
                        gate_words,
                        tile_base,
                        tile_row,
                        tile_block,
                        pair_in_block,
                        quartet,
                        tile_rows,
                        tile_columns,
                    );
                    let up = if comptime!(up.is_some()) {
                        ComptimeOption::Some(read_weight_pair::<Q>(
                            up_words,
                            tile_base,
                            tile_row,
                            tile_block,
                            pair_in_block,
                            quartet,
                            tile_rows,
                            tile_columns,
                        ))
                    } else {
                        ComptimeOption::new_None()
                    };
                    #[unroll]
                    for t in 0..tiles_per_warp {
                        // input_offset maps missing routes to the zero row.
                        // The epilogue still stores only the active routes.
                        if comptime!(t == 0 || compute_padded_tiles) || first + t * TOKENS < end {
                            dot_tile::<Q>(
                                &mma,
                                activation_words,
                                &tile,
                                &gate,
                                up.as_ref(),
                                &mut result,
                                &mut up_result,
                                pair,
                                quartet,
                                in_base,
                                out_base,
                                end,
                                padded,
                                stage_input,
                                t,
                                narrow,
                            );
                        }
                    }
                }
            }
            if comptime!(staged_weights || stage_input) && more {
                if comptime!(async_stage) {
                    barrier.as_ref().unwrap().arrive_and_wait();
                } else {
                    sync_cube();
                }
            }
        }
    }

    if comptime!(packed_output) {
        // All warps must finish reading the final K stage before the
        // epilogue reuses its shared memory.
        sync_cube();
    }
    #[unroll]
    for t in 0..tiles_per_warp {
        #[unroll]
        for i in 0usize..4 {
            let token = out_base + t * TOKENS + i % 2;
            let r = row + i / 2 * 8;
            if token < end && (comptime!(rows.is_multiple_of(ROWS)) || r < rows) {
                let original = if comptime!(ordered_intermediate && up.is_some()) {
                    token
                } else {
                    read_row(routes, order, token, 1usize)
                };
                let mut value = result[t * 4 + i];
                if comptime!(up.is_some()) {
                    value = value / (1.0f32 + (-value).exp()) * up_result[t * 4 + i];
                }
                let bits = u32::reinterpret(select(valid_expert, value, f32::NAN));
                if comptime!(packed_output) {
                    stage[(token - first) * block_rows + r - block_first_row] = bits;
                } else {
                    output[original * rows + r] = bits;
                }
            }
        }
    }
    if comptime!(packed_output) {
        sync_cube();
        // Each eight-lane subgroup packs four neighboring output channels.
        let lanes = comptime!(ACTIVATION_PACK_LANES);
        let subgroup = UNIT_POS as usize / lanes;
        let value_offset = UNIT_POS as usize % lanes * ACTIVATION_PACK_VALUES_PER_LANE;
        for token in range_stepped(subgroup, end - first, CUBE_DIM as usize / lanes) {
            let mut values = Vector::<f32, Const<4>>::empty();
            #[unroll]
            for i in 0usize..ACTIVATION_PACK_VALUES_PER_LANE {
                values.insert(
                    i,
                    f32::reinterpret(stage[token * block_rows + value_offset + i]),
                );
            }
            let group = (first + token) * comptime!(rows / 32) + block_first_row / 32;
            pack_activation_group(values, output, group);
        }
    }
}

#[cube]
fn dot_tile<Q: Int8MmaFormat>(
    mma: &MmaDefinition<i8, i8, i32>,
    input: &[u32],
    tile: &RouteTile,
    gate: &WeightPair,
    up: ComptimeOption<&WeightPair>,
    result: &mut Array<f32>,
    up_result: &mut Array<f32>,
    pair: usize,
    quartet: usize,
    in_base: usize,
    out_base: usize,
    end: usize,
    #[comptime] padded: bool,
    #[comptime] stage_input: bool,
    #[comptime] t: usize,
    #[comptime] narrow: bool,
) {
    let (a, b, c, d) = activation_pair(
        input,
        tile.read[t],
        pair,
        quartet,
        in_base + t * TOKENS < end,
        padded,
        stage_input,
    );
    let mut b0 = Array::<Vector<i8, Const<4>>>::new(2usize);
    let mut b1 = Array::<Vector<i8, Const<4>>>::new(2usize);
    b0[0] = Vector::reinterpret(a);
    b0[1] = Vector::reinterpret(b);
    b1[0] = Vector::reinterpret(c);
    b1[1] = Vector::reinterpret(d);
    let mut scales = Array::<f32>::new(4usize);
    let mut sums = Array::<f32>::new(4usize);
    #[unroll]
    for i in 0usize..2 {
        let token = if comptime!(i == 0) {
            tile.out0[t]
        } else {
            tile.out1[t]
        };
        let (scale0, sum0, scale1, sum1) = activation_affine_pair(
            input,
            token,
            pair,
            out_base + t * TOKENS + i < end,
            padded,
            stage_input,
        );
        scales[i] = scale0;
        sums[i] = sum0;
        scales[i + 2] = scale1;
        sums[i + 2] = sum1;
    }
    dot_group::<Q>(
        mma, &gate.lo, &b0, gate, &scales, &sums, result, 0usize, t, narrow,
    );
    dot_group::<Q>(
        mma, &gate.hi, &b1, gate, &scales, &sums, result, 1usize, t, narrow,
    );
    if comptime!(up.is_some()) {
        let up = up.unwrap();
        dot_group::<Q>(
            mma, &up.lo, &b0, up, &scales, &sums, up_result, 0usize, t, narrow,
        );
        dot_group::<Q>(
            mma, &up.hi, &b1, up, &scales, &sums, up_result, 1usize, t, narrow,
        );
    }
}
