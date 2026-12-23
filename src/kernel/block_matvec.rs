//! Packed matvec over word-addressable blocks. One subgroup computes one row.
use crate::quantized_format::QuantFormat;
use crate::quantized_format::gguf::block_dot::{BlockDotFormat, DotWord};
use crate::quantized_format::gguf::{Q4_K, read_q4_k_pair_aligned};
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
    let rows = output.shape(1);
    let base = (first_row + row % rows) * columns;
    let input_base = row / rows * columns;
    let start = work % partitions * (columns / partitions);
    let end = start + columns / partitions;
    let mut sum = 0.0f32;
    for col in range_stepped(start + lane, end, plane) {
        sum += input[input_base + col] * f32::reinterpret(weights[base + col]);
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
    #[comptime] interleave: bool,
    #[comptime] vectorized_input: bool,
) {
    let plane = PLANE_DIM as usize;
    let row = CUBE_POS * (CUBE_DIM as usize / plane) + PLANE_POS as usize;
    if row >= output.len() {
        terminate!();
    }
    // Visit the same 64 output rows of every route before moving to the
    // next stripe. Repeated expert IDs can then hit the same cached weights.
    // Only the order of independent rows changes, never the dot reduction.
    let row = if comptime!(interleave) {
        let routes = ids.unwrap().len();
        let stripe = row / 64;
        (stripe % routes) * rows + stripe / routes * 64 + row % 64
    } else {
        row
    };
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
    let input_base = if comptime!(ids.is_some() && !expanded) {
        route / ids.unwrap().shape(1) * columns
    } else {
        route * columns
    };
    let value = dot_row::<Q>(
        input,
        weights,
        up,
        input_base,
        expert * rows + row % rows,
        columns,
        vectorized_input,
        false,
    );
    if lane == 0 {
        output[row] = value;
    }
}

/// One token splits gate and up across warps. During verification,
/// a warp can project both tokens in a pair with one expert weight row.
#[cube(launch_unchecked)]
pub(crate) fn routed_gate_up(
    input: &Tensor<f32>,
    gate: &Tensor<u32>,
    up: &Tensor<u32>,
    ids: &Tensor<i32>,
    output: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] experts: usize,
    #[comptime] single: bool,
    #[comptime] grouped_routes: usize,
) {
    let lane = UNIT_POS_PLANE as usize;
    let warp = PLANE_POS as usize;
    let index = if comptime!(single) {
        CUBE_POS
    } else {
        CUBE_POS * (CUBE_DIM as usize / 32) + warp
    };
    let route = index / rows;
    // Transpose each pair of eight-route lists without changing output order.
    let route = if comptime!(single) {
        route
    } else {
        route / 16 * 16 + route % 2 * 8 + route % 16 / 2
    };
    let row = index % rows;
    let dest = route * rows + row;
    let id = ids[route];
    // In single-token mode both warps see the same ID and exit together.
    if id < 0 || usize::cast_from(id) >= experts {
        if lane == 0 && (!single || warp == 0) {
            output[dest] = f32::NAN;
        }
        terminate!();
    }
    let weight_row = usize::cast_from(id) * rows + row;
    if comptime!(single) {
        let mut shared = Shared::<[f32]>::new_slice(1usize);
        let value = if warp == 0 {
            dot_row::<Q4_K>(
                input,
                gate,
                ComptimeOption::new_None(),
                0,
                weight_row,
                columns,
                true,
                true,
            )
        } else {
            dot_row::<Q4_K>(
                input,
                up,
                ComptimeOption::new_None(),
                0,
                weight_row,
                columns,
                true,
                true,
            )
        };
        if warp == 1 && lane == 0 {
            shared[0] = value;
        }
        sync_cube();
        if UNIT_POS_X == 0 {
            output[dest] = value / (1.0f32 + (-value).exp()) * shared[0];
        }
    } else if comptime!(grouped_routes > 0) {
        // Stable ordering by original route slot within an expert. Ballot
        // once per 32 slots, including matches at different top-k ranks.
        // Each warp owns one row. Its lanes all see the same membership.
        let votes = plane_ballot(ids[lane % comptime!(grouped_routes.min(32))] == id);
        let lo = if comptime!(grouped_routes == 16) {
            votes.extract(0usize) & 0xffffu32
        } else {
            votes.extract(0usize)
        };
        let mut hi = 0u32;
        if comptime!(grouped_routes == 64) {
            hi = plane_ballot(ids[32 + lane] == id).extract(0usize);
        }
        let bit = 1u32 << u32::cast_from(route % 32);
        let before = bit - 1u32;
        let rank = if route < 32 {
            (lo & before).count_ones()
        } else {
            lo.count_ones() + (hi & before).count_ones()
        };
        // Pair consecutive members. An odd member is written by its
        // predecessor. An unmatched last member uses the single-input loop.
        if rank % 2 == 1 {
            terminate!();
        }
        let after = !(before | bit);
        let rest = if route < 32 { lo & after } else { 0u32 };
        let tail = if route >= 32 { hi & after } else { hi };
        let base = route / 8 * columns;
        if rest != 0 || tail != 0 {
            let partner = usize::cast_from(select(
                rest != 0,
                rest.trailing_zeros(),
                32u32 + tail.trailing_zeros(),
            ));
            project_gate_up(
                input,
                gate,
                up,
                output,
                base,
                weight_row,
                dest,
                partner * rows + row,
                partner / 8 * columns,
                columns,
                true,
            );
        } else {
            project_gate_up(
                input, gate, up, output, base, weight_row, dest, dest, base, columns, false,
            );
        }
    } else {
        project_gate_up(
            input,
            gate,
            up,
            output,
            route / 8 * columns,
            weight_row,
            dest,
            dest,
            0usize,
            columns,
            false,
        );
    }
}

/// Share packed loads and decoded fragments, keeping independent
/// accumulators and the original block and warp reduction order.
#[cube]
fn project_gate_up(
    input: &Tensor<f32>,
    gate: &Tensor<u32>,
    up: &Tensor<u32>,
    output: &mut Tensor<f32>,
    base: usize,
    weight_row: usize,
    dest: usize,
    other: usize,
    second: usize,
    #[comptime] columns: usize,
    #[comptime] paired: bool,
) {
    let lane = UNIT_POS_PLANE as usize;
    let mut gate_sum = 0.0f32;
    let mut up_sum = 0.0f32;
    let mut other_gate = 0.0f32;
    let mut other_up = 0.0f32;
    for block in 0..comptime!(columns / 256) {
        let offset = base + block * 256 + lane / 8 * 64 + lane % 8 * 4;
        let x = load_quartet(input, offset, true);
        let y = load_quartet(input, offset + 32, true);
        let weight_block = weight_row * (columns / 256) + block;
        let (gate_lo, gate_hi) =
            read_q4_k_pair_aligned(gate.as_slice(), weight_block, lane / 8, lane % 8);
        let (up_lo, up_hi) =
            read_q4_k_pair_aligned(up.as_slice(), weight_block, lane / 8, lane % 8);
        gate_sum += dot(x, &gate_lo) + dot(y, &gate_hi);
        up_sum += dot(x, &up_lo) + dot(y, &up_hi);
        if comptime!(paired) {
            let next = second + (offset - base);
            let z = load_quartet(input, next, true);
            let w = load_quartet(input, next + 32, true);
            other_gate += dot(z, &gate_lo) + dot(w, &gate_hi);
            other_up += dot(z, &up_lo) + dot(w, &up_hi);
        }
    }
    let value = plane_sum(gate_sum);
    let result = value / (1.0f32 + (-value).exp()) * plane_sum(up_sum);
    if lane == 0 {
        output[dest] = result;
    }
    if comptime!(paired) {
        let value = plane_sum(other_gate);
        let result = value / (1.0f32 + (-value).exp()) * plane_sum(other_up);
        if lane == 0 {
            output[other] = result;
        }
    }
}

/// One workgroup per output element. Each warp uses the regular matvec
/// dot product, then shares only the weighted scalars for ordered reduction.
#[cube(launch_unchecked)]
pub(crate) fn routed_down<Q: BlockDotFormat>(
    input: &Tensor<f32>,
    packed: &Tensor<u32>,
    ids: &Tensor<i32>,
    weights: &Tensor<f32>,
    output: &mut Tensor<f32>,
    #[comptime] aligned_q4: bool,
    #[comptime] interleave: bool,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] experts: usize,
    #[comptime] vectorized_input: bool,
) {
    let index = CUBE_POS;
    if index >= output.len() {
        terminate!();
    }
    // Keep corresponding rows of adjacent tokens close for Q6_K reuse.
    let index = if comptime!(interleave) {
        let stripe = index / 64;
        stripe % 2 * rows + stripe / 2 * 64 + index % 64
    } else {
        index
    };
    let mut products = Shared::<[f32]>::new_slice(8usize);
    for part in 0usize..4 {
        let expert = part * 2 + PLANE_POS as usize;
        let route = index / rows * 8 + expert;
        let id = ids[route];
        let mut value = f32::reinterpret(0x7fc00000u32);
        // An invalid route must still reach the workgroup barrier.
        if id >= 0 && usize::cast_from(id) < experts {
            value = dot_row::<Q>(
                input,
                packed,
                ComptimeOption::new_None(),
                route * columns,
                usize::cast_from(id) * rows + index % rows,
                columns,
                vectorized_input,
                aligned_q4,
            );
        }
        // Store the rounded product before the ordered sum. Contracting
        // this multiplication into the addition can change greedy tokens.
        if UNIT_POS_PLANE == 0 {
            products[expert] = value * weights[route];
        }
    }
    sync_cube();
    if UNIT_POS_X == 0 {
        let mut total = 0.0f32;
        #[unroll]
        for i in 0usize..8 {
            total += products[i];
        }
        output[index] = total;
    }
}

/// The 16-byte Q4_K header is safe to read as one vector when the
/// base address is aligned. All 144-byte blocks preserve that alignment.
#[cube]
fn read_pair<Q: BlockDotFormat>(
    raw: &[u32],
    block: usize,
    pair: usize,
    quartet: usize,
    #[comptime] aligned: bool,
) -> (DotWord, DotWord) {
    if comptime!(aligned && Q::BLOCK_LAYOUT == Q4_K::BLOCK_LAYOUT) {
        read_q4_k_pair_aligned(raw, block, pair, quartet)
    } else {
        Q::read_pair(raw, block, pair, quartet)
    }
}

/// Decode several rows with the single-token accumulation order. Each lane
/// unpacks its two weight fragments once and shares them across the rows.
#[cube(launch_unchecked)]
pub(crate) fn matvec_batch<Q: BlockDotFormat>(
    input: &Tensor<f32>,
    weights: &Tensor<u32>,
    output: &mut Tensor<f32>,
    first_row: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] tokens: usize,
    #[comptime] vectorized_input: bool,
    #[comptime] aligned: bool,
) {
    let row = CUBE_POS * (CUBE_DIM as usize / 32) + PLANE_POS as usize;
    if row >= rows {
        terminate!();
    }
    batch_row::<Q>(
        input,
        weights,
        output,
        first_row,
        row,
        rows,
        columns,
        tokens,
        vectorized_input,
        aligned,
    );
}

/// The three projections have independent row ranges and can use different
/// packed value weights. No concatenation or intermediate output is needed.
#[cube(launch_unchecked)]
pub(crate) fn matvec_qkv<Q: BlockDotFormat, V: BlockDotFormat>(
    input: &Tensor<f32>,
    q: &Tensor<u32>,
    k: &Tensor<u32>,
    v: &Tensor<u32>,
    q_out: &mut Tensor<f32>,
    k_out: &mut Tensor<f32>,
    v_out: &mut Tensor<f32>,
    #[comptime] q_rows: usize,
    #[comptime] kv_rows: usize,
    #[comptime] columns: usize,
    #[comptime] tokens: usize,
    #[comptime] vectorized_input: bool,
    #[comptime] aligned: bool,
) {
    let row = CUBE_POS * (CUBE_DIM as usize / 32) + PLANE_POS as usize;
    if row < q_rows {
        batch_row::<Q>(
            input,
            q,
            q_out,
            0,
            row,
            q_rows,
            columns,
            tokens,
            vectorized_input,
            aligned,
        );
    } else if row < q_rows + kv_rows {
        batch_row::<Q>(
            input,
            k,
            k_out,
            0,
            row - q_rows,
            kv_rows,
            columns,
            tokens,
            vectorized_input,
            aligned,
        );
    } else if row < q_rows + 2 * kv_rows {
        batch_row::<V>(
            input,
            v,
            v_out,
            0,
            row - q_rows - kv_rows,
            kv_rows,
            columns,
            tokens,
            vectorized_input,
            aligned,
        );
    }
}

#[cube]
fn batch_row<Q: BlockDotFormat>(
    input: &Tensor<f32>,
    weights: &Tensor<u32>,
    output: &mut Tensor<f32>,
    first_row: usize,
    row: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] tokens: usize,
    #[comptime] vectorized_input: bool,
    #[comptime] aligned: bool,
) {
    let lane = UNIT_POS_PLANE as usize;
    let pair = lane / 8;
    let quartet = lane % 8;
    let blocks = comptime!(columns / 256);
    let mut sums = Array::<f32>::new(tokens);
    #[unroll]
    for t in 0..tokens {
        sums[t] = 0.0f32;
    }
    for block in 0..blocks {
        let low = block * 256 + pair * 64 + quartet * 4;
        let (a, b) = read_pair::<Q>(
            weights.as_slice(),
            (first_row + row) * blocks + block,
            pair,
            quartet,
            aligned,
        );
        #[unroll]
        for t in 0..tokens {
            let x = load_quartet(input, t * columns + low, vectorized_input);
            let y = load_quartet(input, t * columns + low + 32, vectorized_input);
            sums[t] += dot(x, &a) + dot(y, &b);
        }
    }
    #[unroll]
    for t in 0..tokens {
        let sum = plane_sum(sums[t]);
        if lane == 0 {
            output[t * rows + row] = sum;
        }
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
                false,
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
                false,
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
    #[comptime] aligned_q4: bool,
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
        let (gate0, gate1) = read_pair::<Q>(
            weights.as_slice(),
            weight_block + block,
            pair,
            quartet,
            aligned_q4,
        );
        sum += dot(input_low, &gate0) + dot(input_high, &gate1);
        if comptime!(up.is_some()) {
            let (up0, up1) =
                Q::read_pair(up.unwrap().as_slice(), weight_block + block, pair, quartet);
            sum_up += dot(input_low, &up0) + dot(input_high, &up1);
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
fn dot(input: Vector<f32, Const<4>>, weight: &DotWord) -> f32 {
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
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] tokens: usize,
    #[comptime] unroll_decode: bool,
    #[comptime] vectorized_input: bool,
) {
    let row = CUBE_POS * (CUBE_DIM as usize / 32) + PLANE_POS as usize;
    q8_row(
        input,
        words,
        output,
        row,
        first_row,
        rows,
        columns,
        tokens,
        unroll_decode,
        vectorized_input,
    );
}

/// Schedule two projections together so narrow gates can run alongside
/// larger matrices without a separate launch.
#[cube(launch_unchecked)]
pub(crate) fn matvec_q8_pair(
    input: &Tensor<f32>,
    left: &Tensor<u16>,
    right: &Tensor<u16>,
    a: &mut Tensor<f32>,
    b: &mut Tensor<f32>,
    #[comptime] left_rows: usize,
    #[comptime] right_rows: usize,
    #[comptime] columns: usize,
    #[comptime] vectorized_input: bool,
) {
    let row = CUBE_POS * (CUBE_DIM as usize / 32) + PLANE_POS as usize;
    if row < left_rows {
        q8_row(
            input,
            left,
            a,
            row,
            0,
            left_rows,
            columns,
            1usize,
            true,
            vectorized_input,
        );
    } else {
        q8_row(
            input,
            right,
            b,
            row - left_rows,
            0,
            right_rows,
            columns,
            1usize,
            true,
            vectorized_input,
        );
    }
}

#[cube]
fn q8_row(
    input: &Tensor<f32>,
    words: &Tensor<u16>,
    output: &mut Tensor<f32>,
    row: usize,
    first_row: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] tokens: usize,
    #[comptime] unroll_decode: bool,
    #[comptime] vectorized_input: bool,
) {
    if row >= rows {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    // Decode each weight quartet once for all rows of a short draft.
    // Each row retains the original lane assignment and FP32 sum order.
    let mut sums = Array::<f32>::new(tokens);
    #[unroll]
    for t in 0..tokens {
        sums[t] = 0.0f32;
    }
    // Expose independent loads from several blocks while retaining the
    // original accumulation order. Keep register use bounded for drafts.
    let tiles = comptime!(
        if unroll_decode && tokens == 1 && columns.is_multiple_of(1024) {
            8usize
        } else {
            1usize
        }
    );
    for group in 0..columns / 128 / tiles {
        #[unroll]
        for tile in 0..tiles {
            let i = group * tiles + tile;
            let block = (first_row + row) * (columns / 32) + i * 4 + lane / 8;
            let scale = f32::cast_from(half::f16::reinterpret(words[block * 17]));
            let pair = block * 17 + 1 + (lane % 8) * 2;
            let mut weights = Array::<f32>::new(4usize);
            #[unroll]
            for j in 0usize..2 {
                let bits = u32::cast_from(words[pair + j]);
                let lo = (i32::cast_from(bits & 255) ^ 128) - 128;
                let hi = (i32::cast_from(bits >> 8) ^ 128) - 128;
                weights[j * 2] = scale * f32::cast_from(lo);
                weights[j * 2 + 1] = scale * f32::cast_from(hi);
            }
            #[unroll]
            for t in 0..tokens {
                let x = load_quartet(input, t * columns + i * 128 + lane * 4, vectorized_input);
                #[unroll]
                for j in 0usize..4 {
                    sums[t] += x.extract(j) * weights[j];
                }
            }
        }
    }
    #[unroll]
    for t in 0..tokens {
        let value = plane_sum(sums[t]);
        if lane == 0 {
            output[t * rows + row] = value;
        }
    }
}

/// Keep the lane-strided FP32 reduction of matmul_plane, but read aligned
/// BF16 words directly and reuse them for each token in the draft.
#[cube(launch_unchecked)]
pub(crate) fn matvec_bf16(
    input: &Tensor<f32>,
    words: &Tensor<u16>,
    output: &mut Tensor<f32>,
    first_row: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] tokens: usize,
) {
    let row = CUBE_POS * (CUBE_DIM as usize / 32) + PLANE_POS as usize;
    if row >= rows {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let mut sums = Array::<f32>::new(tokens);
    #[unroll]
    for t in 0..tokens {
        sums[t] = 0.0f32;
    }
    for i in 0..columns / 128 {
        #[unroll]
        for j in 0usize..4 {
            let col = i * 128 + j * 32 + lane;
            let w =
                f32::reinterpret(u32::cast_from(words[(first_row + row) * columns + col]) << 16);
            #[unroll]
            for t in 0..tokens {
                sums[t] += input[t * columns + col] * w;
            }
        }
    }
    #[unroll]
    for t in 0..tokens {
        let value = plane_sum(sums[t]);
        if lane == 0 {
            output[t * rows + row] = value;
        }
    }
}
