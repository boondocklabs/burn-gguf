//! CubeCL implementations shared by the attention dispatch entry points.

use cubecl::prelude::*;

pub(super) const PARTITION: usize = 256;
pub(super) const FLASH_QUERIES: usize = 4;
pub(super) const KV_TILE: usize = 8;

#[cube]
fn current_position(position: usize, device_position: ComptimeOption<&Tensor<i32>>) -> usize {
    if comptime!(device_position.is_some()) {
        usize::cast_from(device_position.unwrap()[0])
    } else {
        position
    }
}

#[cube]
fn rotate<P: Float>(
    a: f32,
    b: f32,
    position: usize,
    pair: usize,
    #[comptime] dim: usize,
    #[comptime] base_bits: u64,
) -> (f32, f32) {
    if comptime!(f64::from_bits(base_bits) <= 0.0) {
        (a, b)
    } else {
        let (sine, cosine) = rotation::<P>(position, pair, dim, base_bits);
        (a * cosine - b * sine, a * sine + b * cosine)
    }
}

#[cube]
fn rotation<P: Float>(
    position: usize,
    pair: usize,
    #[comptime] dim: usize,
    #[comptime] base_bits: u64,
) -> (f32, f32) {
    let factor = comptime!(-2.0f64 * f64::from_bits(base_bits).ln() / (dim as f64));
    let frequency = (P::cast_from(factor) * P::cast_from(pair)).exp();
    let angle = P::cast_from(position) * frequency;
    (f32::cast_from(angle.sin()), f32::cast_from(angle.cos()))
}

#[cube(launch_unchecked)]
pub(super) fn rotary_factors<P: Float>(
    factors: &mut Tensor<f32>,
    position: usize,
    #[comptime] dim: usize,
    #[comptime] base_bits: u64,
) {
    let index = ABSOLUTE_POS as usize;
    let pairs = comptime!(dim / 2);
    if index >= factors.len() / 2 {
        terminate!();
    }
    let (sine, cosine) = rotation::<P>(position + index / pairs, index % pairs, dim, base_bits);
    factors[index * 2] = sine;
    factors[index * 2 + 1] = cosine;
}

#[cube(launch_unchecked)]
pub(super) fn rotary<P: Float>(
    input: &Tensor<f32>,
    output: &mut Tensor<f32>,
    device_position: ComptimeOption<&Tensor<i32>>,
    seq: usize,
    position: usize,
    #[comptime] heads: usize,
    #[comptime] dim: usize,
    #[comptime] base_bits: u64,
    #[comptime] group_size: usize,
) {
    let pairs_per_head = comptime!(dim / 2);
    let head_groups = comptime!(heads.div_ceil(group_size));
    let index = ABSOLUTE_POS as usize;
    let token = index / (pairs_per_head * head_groups);
    if token * (heads * dim) >= input.len() {
        terminate!();
    }
    let pair = index % pairs_per_head;
    let first_head = index / pairs_per_head % head_groups * group_size;
    let (sine, cosine) = if comptime!(f64::from_bits(base_bits) <= 0.0) {
        (0.0f32.runtime(), 1.0f32.runtime())
    } else {
        rotation::<P>(
            current_position(position, device_position) + token % seq,
            pair,
            dim,
            base_bits,
        )
    };
    #[unroll]
    for offset in 0usize..group_size {
        let head = first_head + offset;
        if comptime!(heads.is_multiple_of(group_size)) || head < heads {
            let at = (token * heads + head) * dim + 2 * pair;
            let a = input[at];
            let b = input[at + 1];
            if comptime!(f64::from_bits(base_bits) <= 0.0) {
                output[at] = a;
                output[at + 1] = b;
            } else {
                output[at] = a * cosine - b * sine;
                output[at + 1] = a * sine + b * cosine;
            }
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn append<P: Float, K: Float>(
    k: &Tensor<f32>,
    v: &Tensor<f32>,
    cache_k: &mut Tensor<K>,
    cache_v: &mut Tensor<K>,
    query: ComptimeOption<&Tensor<f32>>,
    rotated: ComptimeOption<&mut Tensor<f32>>,
    device_position: ComptimeOption<&Tensor<i32>>,
    factors: ComptimeOption<&Tensor<f32>>,
    seq: usize,
    kv_heads: usize,
    capacity: usize,
    position: usize,
    #[comptime] dim: usize,
    #[comptime] base_bits: u64,
    #[comptime] query_heads: usize,
) {
    let mut pair = ABSOLUTE_POS as usize;
    if comptime!(query.is_some()) {
        let query = query.unwrap();
        if comptime!(factors.is_some()) {
            let group_size = comptime!(query_heads.min(8));
            let groups = comptime!(query_heads.div_ceil(group_size));
            let pairs_per_token = comptime!(groups * (dim / 2));
            let query_pairs = query.len() / (query_heads * dim) * pairs_per_token;
            if pair < query_pairs {
                let token = pair / pairs_per_token;
                let coordinate = pair % (dim / 2) * 2;
                let first_head = pair / (dim / 2) % groups * group_size;
                let at = token % seq * dim + coordinate;
                let factors = factors.unwrap();
                let sine = factors[at];
                let cosine = factors[at + 1];
                let output = rotated.unwrap();
                #[unroll]
                for offset in 0usize..group_size {
                    let head = first_head + offset;
                    if comptime!(query_heads.is_multiple_of(group_size)) || head < query_heads {
                        let at = (token * query_heads + head) * dim + coordinate;
                        let a = query[at];
                        let b = query[at + 1];
                        output[at] = a * cosine - b * sine;
                        output[at + 1] = a * sine + b * cosine;
                    }
                }
                terminate!();
            }
            pair -= query_pairs;
        } else if pair < query.len() / 2 {
            let at = pair * 2;
            let (a, b) = rotate::<P>(
                query[at],
                query[at + 1],
                current_position(position, device_position)
                    + pair / (query_heads * (dim / 2)) % seq,
                pair % (dim / 2),
                dim,
                base_bits,
            );
            let output = rotated.unwrap();
            output[at] = a;
            output[at + 1] = b;
            terminate!();
        } else {
            pair -= query.len() / 2;
        }
    }
    let index = 2 * pair;
    if index >= k.len() {
        terminate!();
    }
    let coordinate = index % dim;
    let head = index / dim % kv_heads;
    let token = index / dim / kv_heads % seq;
    let batch = index / dim / kv_heads / seq;
    let position = current_position(position, device_position) + token;
    let dst = ((batch * kv_heads + head) * capacity + position % capacity) * dim + coordinate;
    let a = k[index];
    let b = k[index + 1];
    let (a, b) = if comptime!(factors.is_some()) {
        let factors = factors.unwrap();
        let at = token * dim + coordinate;
        let sine = factors[at];
        let cosine = factors[at + 1];
        (a * cosine - b * sine, a * sine + b * cosine)
    } else {
        rotate::<P>(a, b, position, coordinate / 2, dim, base_bits)
    };
    cache_k[dst] = K::cast_from(a);
    cache_k[dst + 1] = K::cast_from(b);
    cache_v[dst] = K::cast_from(v[index]);
    cache_v[dst + 1] = K::cast_from(v[index + 1]);
}

#[cube(launch_unchecked)]
pub(super) fn resize<K: Float>(
    old_k: &Tensor<K>,
    old_v: &Tensor<K>,
    k: &mut Tensor<K>,
    v: &mut Tensor<K>,
    old_capacity: usize,
    capacity: usize,
    position: usize,
    #[comptime] dim: usize,
) {
    let index = ABSOLUTE_POS as usize;
    if index >= k.len() {
        terminate!();
    }
    let head = index / dim / capacity;
    let slot = index / dim % capacity;
    let boundary = position % capacity;
    let distance = if slot < boundary {
        boundary - slot
    } else {
        capacity - slot + boundary
    };
    if distance <= old_capacity && distance <= position {
        let source =
            (head * old_capacity + (position - distance) % old_capacity) * dim + index % dim;
        k[index] = old_k[source];
        v[index] = old_v[source];
    } else {
        k[index] = K::new(0.0);
        v[index] = K::new(0.0);
    }
}

/// Copy a wrapped range into chronological order for tiled attention.
#[cube(launch_unchecked)]
pub(super) fn gather_ring<K: Float>(
    k: &Tensor<K>,
    v: &Tensor<K>,
    keys_out: &mut Tensor<K>,
    values_out: &mut Tensor<K>,
    start: usize,
    capacity: usize,
    keys: usize,
    #[comptime] dim: usize,
) {
    let at = ABSOLUTE_POS as usize;
    if at >= keys_out.len() {
        terminate!();
    }
    let key = at / dim % keys + start;
    let slot = if key < capacity { key } else { key - capacity };
    let source = (at / (keys * dim) * capacity + slot) * dim + at % dim;
    keys_out[at] = k[source];
    values_out[at] = v[source];
}

#[cube(launch_unchecked)]
pub(super) fn update_positions(
    token: &mut Tensor<i32>,
    positions: &mut Tensor<i32>,
    value: i32,
    position: i32,
) {
    if UNIT_POS_X == 0 {
        token[0] = value;
        positions[0] = position;
    }
}

/// Select eight of 128 scores using warp-wide integer reductions.
/// The high word of topk_key preserves FP32 order, mapping NaNs to
/// zero. Resolve ties with the lowest ID, as in compact_topk.
#[cube(launch_unchecked)]
pub(super) fn top8(
    input: &Tensor<f32>,
    weights: &mut Tensor<f32>,
    ids: &mut Tensor<i32>,
    #[comptime] sigmoid: bool,
) {
    let row = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let mut keys = Array::<u32>::new(4usize);
    #[unroll]
    for i in 0usize..4 {
        let id = i * 32 + lane;
        let value = input[row * 128 + id];
        keys[i] = if comptime!(sigmoid) {
            // Rank after rounding, including ties in the saturated tails.
            // Nonnegative sigmoid scores are ordered by their raw bits.
            let score = (-((-value).exp() + 1.0f32).ln()).exp();
            select(
                score == score,
                u32::reinterpret(score) | 0x80000000u32,
                0u32,
            )
        } else {
            u32::cast_from(topk_key(value, id) >> 32)
        };
    }
    #[unroll]
    for rank in 0usize..8 {
        let best = plane_max(max(max(keys[0], keys[1]), max(keys[2], keys[3])));
        let mut id = u32::MAX.runtime();
        #[unroll]
        for i in 0usize..4 {
            id = min(
                id,
                select(keys[i] == best, u32::cast_from(i * 32 + lane), u32::MAX),
            );
        }
        let winner = plane_min(id);
        if lane == 0 {
            ids[row * 8 + rank] = select(best == 0u32, -1i32, i32::cast_from(winner));
            let weight = if comptime!(sigmoid) {
                f32::reinterpret(best & 0x7fffffffu32)
            } else {
                input[row * 128 + usize::cast_from(winner)]
            };
            weights[row * 8 + rank] = select(best == 0u32, f32::NEG_INFINITY, weight);
        }
        #[unroll]
        for i in 0usize..4 {
            keys[i] = select(winner == u32::cast_from(i * 32 + lane), 0u32, keys[i]);
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn compact_topk(
    probabilities: &Tensor<f32>,
    weights: &mut Tensor<f32>,
    ids: &mut Tensor<i32>,
    experts: usize,
    count: usize,
    #[comptime] plane: usize,
    #[comptime] sigmoid: bool,
) {
    let row = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let columns = comptime!(128usize.div_ceil(plane));
    let mut used = Array::<bool>::new(columns);
    let mut scores = Array::<f32>::new(columns);
    #[unroll]
    for i in 0..columns {
        let candidate = i * plane + lane;
        used[i] = candidate >= experts;
        scores[i] = 0.0f32;
        if candidate < experts {
            let value = probabilities[row * experts + candidate];
            // Match Burn Fusion's sigmoid before ranking, including saturated ties.
            scores[i] = if comptime!(sigmoid) {
                (-((-value).exp() + 1.0f32).ln()).exp()
            } else {
                value
            };
        }
    }
    for rank in 0..count {
        let mut best = f32::NEG_INFINITY.runtime();
        let mut id = u32::MAX.runtime();
        #[unroll]
        for i in 0..columns {
            let candidate = u32::cast_from(i * plane + lane);
            let score = scores[i];
            if !used[i] && (score > best || (score == best && candidate < id)) {
                best = score;
                id = candidate;
            }
        }
        if comptime!(plane > 1) {
            let maximum = plane_max(best);
            id = plane_min(select(best == maximum, id, u32::MAX));
            best = maximum;
        }
        if lane == 0 {
            weights[row * count + rank] = best;
            ids[row * count + rank] = i32::cast_from(id);
        }
        #[unroll]
        for i in 0..columns {
            if i * plane + lane == usize::cast_from(id) {
                used[i] = true;
            }
        }
    }
}

#[cube]
fn topk_key(score: f32, id: usize) -> u64 {
    let bits = if score == 0.0f32 {
        0u32
    } else {
        u32::reinterpret(score)
    };
    let mask = if bits & 0x80000000u32 != 0 {
        u32::MAX
    } else {
        0x80000000u32
    };
    let key = (u64::cast_from(bits ^ mask) << 32) | u64::cast_from(u32::MAX - u32::cast_from(id));
    select(score == score, key, 0u64)
}

#[cube]
fn topk_candidate(input: &Tensor<f32>, id: usize, experts: usize) -> u64 {
    if id < experts {
        topk_key(input[id], id)
    } else {
        0u64.runtime()
    }
}

/// Sort four candidates per lane, then repeatedly advance the winning lane.
#[cube(launch_unchecked)]
pub(super) fn single_row_topk(
    input: &Tensor<f32>,
    weights: &mut Tensor<f32>,
    ids: &mut Tensor<i32>,
    experts: usize,
    count: usize,
) {
    let lane = UNIT_POS_X as usize;
    let plane = PLANE_DIM as usize;
    let a = topk_candidate(input, lane, experts);
    let b = topk_candidate(input, lane + plane, experts);
    let c = topk_candidate(input, lane + 2 * plane, experts);
    let d = topk_candidate(input, lane + 3 * plane, experts);
    let ab_lo = min(a, b);
    let cd_hi = max(c, d);
    let ab_hi = max(a, b);
    let cd_lo = min(c, d);
    let mid_a = min(ab_hi, cd_hi);
    let mid_b = max(ab_lo, cd_lo);
    let mut first = max(ab_hi, cd_hi);
    let mut second = max(mid_a, mid_b);
    let mut third = min(mid_a, mid_b);
    let mut fourth = min(ab_lo, cd_lo);
    for rank in 0..count {
        // Metal supports u64 arithmetic but only 32-bit SIMD reductions.
        // Compare the score first, then the inverted ID among tied scores.
        let score = u32::cast_from(first >> 32);
        let best = plane_max(score);
        let tie = plane_max(select(score == best, u32::cast_from(first), 0u32));
        let winner = (u64::cast_from(best) << 32) | u64::cast_from(tie);
        if lane == 0 {
            let id = u32::MAX - u32::cast_from(winner);
            ids[rank] = i32::reinterpret(id);
            weights[rank] = if winner == 0 {
                f32::NEG_INFINITY
            } else {
                input[usize::cast_from(id)]
            };
        }
        let advance = first == winner;
        first = select(advance, second, first);
        second = select(advance, third, second);
        third = select(advance, fourth, third);
        fourth = select(advance, 0u64, fourth);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct Layout {
    pub seq: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub capacity: usize,
    pub keys: usize,
    pub position: usize,
    pub key_start: usize,
    pub window: usize,
}

#[cube]
fn indexed_slot(blocks: &Tensor<i32>, token: usize, key: usize, limit: usize) -> usize {
    if key >= 2048 {
        return limit / 4 * 4 + (key - 2048);
    }
    let block = blocks[token * 512 + key / 4];
    if block >= 0 && usize::cast_from(block) < limit / 4 {
        return usize::cast_from(block) * 4 + key % 4;
    }
    limit
}

#[cube]
fn key_slot(
    key: usize,
    token: usize,
    query: usize,
    key_start: usize,
    capacity: usize,
    indices: ComptimeOption<&Tensor<i32>>,
    #[comptime] power_of_two: bool,
) -> usize {
    if comptime!(indices.is_some()) {
        indexed_slot(indices.unwrap(), token, key, query + 1)
    } else {
        ring_slot(key_start + key, capacity, power_of_two)
    }
}

#[cube]
fn ring_slot(index: usize, capacity: usize, #[comptime] power_of_two: bool) -> usize {
    if comptime!(power_of_two) {
        index & (capacity - 1)
    } else {
        index % capacity
    }
}

/// The aligned layout keeps every output vector contiguous and puts all
/// (maximum, denominator) pairs in a compact tail of the same allocation.
#[cube]
fn partial_offset(block: usize, #[comptime] dim: usize, #[comptime] aligned: bool) -> usize {
    block * comptime!(if aligned { dim } else { dim + 2 })
}

#[cube]
fn stats_offset(
    block: usize,
    len: usize,
    #[comptime] dim: usize,
    #[comptime] aligned: bool,
) -> usize {
    if comptime!(aligned) {
        len / (dim + 2) * dim + block * 2
    } else {
        block * (dim + 2) + dim
    }
}

/// Four planes cover a 16-key tile. Fetch each value with its key
/// and keep it live until the first plane has normalized the scores.
#[cube]
fn decode_tile_16<K: Float, N: Size>(
    q: &Tensor<Vector<f32, N>>,
    k: &Tensor<Vector<K, N>>,
    v: &Tensor<K>,
    output: &mut Tensor<f32>,
    row: usize,
    part: usize,
    parts: usize,
    cache_row: usize,
    capacity: usize,
    key_start: usize,
    start: usize,
    end: usize,
    #[comptime] power_of_two: bool,
    #[comptime] aligned: bool,
) {
    let thread = UNIT_POS_X as usize;
    let lane = thread % 32;
    let plane_index = thread / 32;
    let block = row * parts + part;
    let values = v.as_slice().as_vectorized().with_vector_size::<N>();
    let mut cached = Array::<Vector<f32, N>>::new(4usize);
    let mut scores = Shared::<[f32]>::new_slice(16usize);
    let query_vec = q[row * 32 + lane];
    #[unroll]
    for i in 0usize..4 {
        let offset = plane_index + 4 * i;
        let key = start + offset;
        let mut score = f32::NEG_INFINITY.runtime();
        cached[i] = Vector::new(0.0f32);
        if key < end {
            let slot = ring_slot(key_start + key, capacity, power_of_two);
            let index = (cache_row + slot) * 32 + lane;
            let key_vec = Vector::<f32, N>::cast_from(k[index]);
            cached[i] = Vector::<f32, N>::cast_from(values[index]);
            let mut dot = 0.0f32;
            #[unroll]
            for j in 0usize..4 {
                dot += query_vec.extract(j) * key_vec.extract(j);
            }
            score = plane_sum(dot) * comptime!(1.0f32 / 128.0f32.sqrt());
        }
        if lane == 0 {
            scores[offset] = score;
        }
    }
    sync_cube();
    let mut stats = Shared::<[f32]>::new_slice(2usize);
    if plane_index == 0 {
        let mut score = f32::NEG_INFINITY.runtime();
        if lane < 16 {
            score = scores[lane];
        }
        let maximum = plane_max(score);
        let weight = if maximum != f32::NEG_INFINITY {
            (score - maximum).exp()
        } else {
            0.0f32
        };
        let denominator = plane_sum(weight);
        if lane < 16 {
            scores[lane] = weight;
        }
        if lane == 0 {
            stats[0] = maximum;
            stats[1] = denominator;
        }
    }
    sync_cube();
    let mut sum = Vector::<f32, N>::new(0.0f32);
    #[unroll]
    for i in 0usize..4 {
        let weight = scores[plane_index + i * 4];
        if weight != 0.0f32 {
            sum += cached[i] * Vector::new(weight);
        }
    }
    let mut partial = Shared::<[f32]>::new_slice(512usize);
    #[unroll]
    for j in 0usize..4 {
        partial[thread * 4 + j] = sum.extract(j);
    }
    sync_cube();
    let total =
        (partial[thread] + partial[thread + 128]) + (partial[thread + 256] + partial[thread + 384]);
    if parts == 1 {
        output[row * 128 + thread] = select(stats[1] > 0.0f32, total / stats[1], 0.0f32);
    } else {
        output[partial_offset(block, 128usize, aligned) + thread] = total;
        if thread < 2 {
            let info = stats_offset(block, output.len(), 128usize, aligned);
            output[info + thread] = stats[thread];
        }
    }
}

// Two heads, each with 128 scores, four maxima and denominators, and
// four 128-element partial outputs.
pub(super) const PAIR_SHARED_BYTES: usize = 2 * (128 + 2 * 4 + 4 * 128) * size_of::<f32>();

/// Four planes split a 128-key tile. Each lane shares its key and value
/// fragments between two adjacent query heads in the same KV group.
#[cube(launch_unchecked)]
pub(super) fn decode_pair<K: Float, N: Size>(
    q: &Tensor<Vector<f32, N>>,
    k: &Tensor<Vector<K, N>>,
    v: &Tensor<Vector<K, N>>,
    output: &mut Tensor<f32>,
    layout: &Layout,
    position: &Tensor<i32>,
    #[comptime] power_of_two: bool,
    #[comptime] wide_key: bool,
    #[comptime] aligned: bool,
) {
    let parts = (layout.keys + 127) / 128;
    let cube = CUBE_POS_X as usize;
    let token = cube / (16 * parts);
    let part = cube / 16 % parts;
    let head = (cube % 16) * 2;
    let row = token * 32 + head;
    let cache_row = (head / 8) * layout.capacity;
    let next = usize::cast_from(position[0]) + token + 1;
    // Graph cache preparation caps layout.keys at the sliding window.
    let limit = select(
        layout.window == 0,
        layout.keys,
        usize::min(layout.keys, layout.window),
    );
    let keys = usize::min(next, limit);
    let start = part * 128;
    let end = usize::min(start + 128, keys);
    let thread = UNIT_POS_X as usize;
    let lane = thread % 32;
    let warp = thread / 32;
    // Two-key mode combines adjacent four-element dots before the XOR
    // tree, matching the long independent-head kernel.
    let key_lane = lane % 16;
    let mut queries = Array::<Vector<f32, N>>::new(4usize);
    #[unroll]
    for h in 0usize..2 {
        #[unroll]
        for i in 0usize..2 {
            queries[h * 2 + i] = q[(row + h) * 32 + key_lane * 2 + i];
        }
    }
    let mut weights = Shared::<[f32]>::new_slice(256usize);
    for base in range_stepped(start + warp * 2, end, 8usize) {
        let key = base + lane / 16;
        let slot = ring_slot(next - keys + key, layout.capacity, power_of_two);
        let mut dots = Array::<f32>::new(2usize);
        #[unroll]
        for h in 0usize..2 {
            dots[h] = 0.0f32;
        }
        if key < end {
            if comptime!(wide_key) {
                let fragment =
                    k.as_slice().with_vector_size::<Const<8>>()[(cache_row + slot) * 16 + key_lane];
                #[unroll]
                for i in 0usize..2 {
                    #[unroll]
                    for h in 0usize..2 {
                        let mut dot = 0.0f32;
                        #[unroll]
                        for j in 0usize..4 {
                            dot += queries[h * 2 + i].extract(j)
                                * f32::cast_from(fragment.extract(i * 4 + j));
                        }
                        dots[h] += dot;
                    }
                }
            } else {
                #[unroll]
                for i in 0usize..2 {
                    let fragment =
                        Vector::<f32, N>::cast_from(k[(cache_row + slot) * 32 + key_lane * 2 + i]);
                    #[unroll]
                    for h in 0usize..2 {
                        let mut dot = 0.0f32;
                        #[unroll]
                        for j in 0usize..4 {
                            dot += queries[h * 2 + i].extract(j) * fragment.extract(j);
                        }
                        dots[h] += dot;
                    }
                }
            }
        }
        #[unroll]
        for h in 0usize..2 {
            let mut dot = dots[h];
            #[unroll]
            for bit in 0u32..4 {
                dot += plane_shuffle_xor(dot, 1u32 << bit);
            }
            if key_lane == 0 && key < end {
                weights[h * 128 + key - start] = dot * comptime!(1.0f32 / 128.0f32.sqrt());
            }
        }
    }
    sync_cube();
    let mut maxima = Shared::<[f32]>::new_slice(8usize);
    let mut denominators = Shared::<[f32]>::new_slice(8usize);
    let mut scores = Array::<f32>::new(2usize);
    let valid = start + thread < end;
    #[unroll]
    for h in 0usize..2 {
        scores[h] = f32::NEG_INFINITY;
        if valid {
            scores[h] = weights[h * 128 + thread];
        }
        let m = plane_max(scores[h]);
        if lane == 0 {
            maxima[h * 4 + warp] = m;
        }
    }
    sync_cube();
    let mut maximum = Array::<f32>::new(2usize);
    #[unroll]
    for h in 0usize..2 {
        maximum[h] = maxima[h * 4];
        #[unroll]
        for p in 1usize..4 {
            maximum[h] = f32::max(maximum[h], maxima[h * 4 + p]);
        }
        let w = if valid && maximum[h] != f32::NEG_INFINITY {
            (scores[h] - maximum[h]).exp()
        } else {
            0.0f32
        };
        if valid {
            weights[h * 128 + thread] = w;
        }
        let sum = plane_sum(w);
        if lane == 0 {
            denominators[h * 4 + warp] = sum;
        }
    }
    sync_cube();
    let mut sums = Array::<Vector<f32, N>>::new(2usize);
    #[unroll]
    for h in 0usize..2 {
        sums[h] = Vector::new(0.0f32);
    }
    for key in range_stepped(start + warp, end, 4usize) {
        let slot = ring_slot(next - keys + key, layout.capacity, power_of_two);
        let value = Vector::<f32, N>::cast_from(v[(cache_row + slot) * 32 + lane]);
        #[unroll]
        for h in 0usize..2 {
            let w = weights[h * 128 + key - start];
            if w != 0.0f32 {
                sums[h] += value * Vector::new(w);
            }
        }
    }
    let mut partial = Shared::<[f32]>::new_slice(1024usize);
    #[unroll]
    for h in 0usize..2 {
        #[unroll]
        for j in 0usize..4 {
            partial[h * 512 + thread * 4 + j] = sums[h].extract(j);
        }
    }
    sync_cube();
    #[unroll]
    for h in 0usize..2 {
        let block = (row + h) * parts + part;
        let base = h * 512 + thread;
        output[partial_offset(block, 128usize, aligned) + thread] =
            (partial[base] + partial[base + 128]) + (partial[base + 256] + partial[base + 384]);
        if thread == 0 {
            let mut denom = 0.0f32;
            #[unroll]
            for p in 0usize..4 {
                denom += denominators[h * 4 + p];
            }
            let info = stats_offset(block, output.len(), 128usize, aligned);
            output[info] = maximum[h];
            output[info + 1] = denom;
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn partition<K: Float, N: Size>(
    q: &Tensor<Vector<f32, N>>,
    k: &Tensor<Vector<K, N>>,
    v: &Tensor<K>,
    output: &mut Tensor<f32>,
    layout: &Layout,
    device_position: ComptimeOption<&Tensor<i32>>,
    indices: ComptimeOption<&Tensor<i32>>,
    #[comptime] dim: usize,
    #[comptime] plane: usize,
    #[comptime] part_keys: usize,
    #[comptime] threads: usize,
    #[comptime] power_of_two: bool,
    #[comptime] vectorized_values: bool,
    #[comptime] tile_major: bool,
    #[comptime] keys_per_plane: usize,
    #[comptime] wide_key: bool,
    #[comptime] aligned: bool,
    #[comptime] bidirectional: bool,
) {
    let parts = (layout.keys + part_keys - 1) / part_keys;
    let cube = CUBE_POS_X as usize;
    let (row, part) = if comptime!(tile_major) {
        // Neighboring workgroups read the same key tile for adjacent heads.
        (
            cube / (parts * layout.heads) * layout.heads + cube % layout.heads,
            cube / layout.heads % parts,
        )
    } else {
        (cube / parts, cube % parts)
    };
    let block = row * parts + part;
    let head = row % layout.heads;
    let token = row / layout.heads % layout.seq;
    let batch = row / layout.heads / layout.seq;
    let kv_head = head / (layout.heads / layout.kv_heads);
    let cache_row = (batch * layout.kv_heads + kv_head) * layout.capacity;
    let position = current_position(layout.position, device_position);
    let query = position + token;
    let mut keys = layout.keys;
    let mut key_start = layout.key_start;
    if comptime!(bidirectional) {
        // Keep all local draft keys. Only the left window boundary moves.
        let block_end = position + layout.seq;
        keys = usize::min(block_end, keys);
        key_start = block_end - keys;
    } else if comptime!(device_position.is_some()) {
        let limit = select(layout.window == 0, keys, usize::min(keys, layout.window));
        keys = usize::min(query + 1, limit);
        key_start = query + 1 - keys;
    }

    let mut start = part * part_keys;
    let mut end = usize::min(start + part_keys, keys);
    if comptime!(indices.is_some()) {
        end = usize::min(start + part_keys, 2048 + (query + 1) % 4);
    } else {
        // Restrict the tile once. All its remaining keys are visible.
        let window_start = select(
            layout.window == 0,
            0usize,
            query + 1 - usize::min(query + 1, layout.window),
        );
        start = usize::max(start, window_start - usize::min(window_start, key_start));
        if comptime!(!bidirectional) {
            end = usize::min(end, query + 1 - usize::min(query + 1, key_start));
        }
    }

    let thread = UNIT_POS_X as usize;
    let lane = thread % plane;
    let plane_index = thread / plane;
    let planes = comptime!(threads / plane);
    comptime!(assert!(
        threads >= part_keys && threads >= dim && threads % plane == 0
    ));

    if start >= end {
        if thread < dim {
            let dst = if parts == 1 {
                row * dim
            } else {
                partial_offset(block, dim, aligned)
            };
            output[dst + thread] = 0.0f32;
        }
        if thread == 0 && parts > 1 {
            let info = stats_offset(block, output.len(), dim, aligned);
            output[info] = f32::NEG_INFINITY;
            output[info + 1] = 0.0f32;
        }
        terminate!();
    }

    let vector_width = N::value();
    if comptime!(
        part_keys == 16
            && plane == 32
            && threads == 128
            && dim == 128
            && vectorized_values
            && vector_width == 4
            && keys_per_plane == 1
            && indices.is_none()
    ) {
        decode_tile_16(
            q,
            k,
            v,
            output,
            row,
            part,
            parts,
            cache_row,
            layout.capacity,
            key_start,
            start,
            end,
            power_of_two,
            aligned,
        );
        terminate!();
    }
    let vectors = comptime!(dim / vector_width);
    let key_lanes = comptime!(plane / keys_per_plane);
    let key_lane = lane % key_lanes;
    let width = comptime!(vectors.div_ceil(key_lanes));
    comptime!(assert!(
        keys_per_plane == 1 || (keys_per_plane == 2 && width == 2)
    ));
    let vector_base = key_lane * keys_per_plane;
    let vector_stride = comptime!(if keys_per_plane == 1 { plane } else { 1 });
    let mut queries = Array::<Vector<f32, N>>::new(width);
    #[unroll]
    for i in 0..width {
        let d = vector_base + i * vector_stride;
        queries[i] = Vector::new(0.0f32);
        if d < vectors {
            queries[i] = q[row * vectors + d];
        }
    }
    let scale = comptime!(1.0f32 / (dim as f32).sqrt());
    let mut weights = Shared::<[f32]>::new_slice(part_keys);
    let mut maxima = Shared::<[f32]>::new_slice(planes);
    let mut subtotals = Shared::<[f32]>::new_slice(planes);
    for key_base in range_stepped(
        start + plane_index * keys_per_plane,
        end,
        comptime!(planes * keys_per_plane),
    ) {
        let key = key_base + lane / key_lanes;
        let slot = key_slot(
            key,
            token,
            query,
            key_start,
            layout.capacity,
            indices,
            power_of_two,
        );
        let mut dots = Array::<f32>::new(keys_per_plane);
        #[unroll]
        for i in 0..keys_per_plane {
            dots[i] = 0.0f32;
        }
        let visible = if comptime!(indices.is_some()) {
            slot <= query
        } else {
            comptime!(keys_per_plane == 1) || key < end
        };
        if visible {
            if comptime!(wide_key) {
                // Two 16-lane groups, one FP16x8 per lane. Keep both
                // four-component dots separate until the original XOR tree.
                let fragment =
                    k.as_slice().with_vector_size::<Const<8>>()[(cache_row + slot) * 16 + key_lane];
                #[unroll]
                for i in 0usize..2 {
                    #[unroll]
                    for j in 0usize..4 {
                        dots[i] +=
                            queries[i].extract(j) * f32::cast_from(fragment.extract(i * 4 + j));
                    }
                }
            } else {
                #[unroll]
                for i in 0..width {
                    let d = vector_base + i * vector_stride;
                    if d < vectors {
                        let key = Vector::<f32, N>::cast_from(k[(cache_row + slot) * vectors + d]);
                        #[unroll]
                        for j in 0..N::value() {
                            dots[i % keys_per_plane] += queries[i].extract(j) * key.extract(j);
                        }
                    }
                }
            }
        }
        let dot = if comptime!(keys_per_plane == 1) {
            plane_sum(dots[0])
        } else {
            // Each lane holds the two adjacent partials that the full-plane
            // reduction combines in its first XOR step.
            let mut sum = dots[0] + dots[1];
            #[unroll]
            for bit in 0u32..comptime!(key_lanes.ilog2()) {
                sum += plane_shuffle_xor(sum, 1u32 << bit);
            }
            sum
        };
        if key_lane == 0 && (comptime!(keys_per_plane == 1) || key < end) {
            weights[key - start] = select(visible, dot * scale, f32::NEG_INFINITY);
        }
    }
    sync_cube();

    let valid = thread < end - start;
    let mut score = f32::NEG_INFINITY.runtime();
    if valid {
        score = weights[thread];
    }
    let maximum = plane_max(score);
    if lane == 0 {
        maxima[plane_index] = maximum;
    }
    sync_cube();
    let mut maximum = f32::NEG_INFINITY.runtime();
    #[unroll]
    for i in 0..planes {
        maximum = f32::max(maximum, maxima[i]);
    }
    let weight = if valid && maximum != f32::NEG_INFINITY {
        (score - maximum).exp()
    } else {
        0.0f32
    };
    if valid {
        weights[thread] = weight;
    }
    let subtotal = plane_sum(weight);
    if lane == 0 {
        subtotals[plane_index] = subtotal;
    }
    sync_cube();

    let d = thread % dim;
    let stripe = thread / dim;
    let stripes = comptime!(threads / dim);
    let total = if comptime!(
        vectorized_values && vector_width == 4 && dim == plane * 4 && threads == dim
    ) {
        let values = v.as_slice().as_vectorized().with_vector_size::<N>();
        let mut sums = Array::<f32>::new(4usize);
        #[unroll]
        for j in 0..4 {
            sums[j] = 0.0f32;
        }
        // Give each subgroup one of the four independent key accumulators.
        // Vector loads cover the whole head without changing the sum order.
        for key in range_stepped(start + plane_index, end, 4usize) {
            let w = weights[key - start];
            if w != 0.0f32 {
                let slot = key_slot(
                    key,
                    token,
                    query,
                    key_start,
                    layout.capacity,
                    indices,
                    power_of_two,
                );
                let value = values[(cache_row + slot) * plane + lane];
                #[unroll]
                for j in 0..4 {
                    sums[j] += w * f32::cast_from(value.extract(j));
                }
            }
        }
        let mut partials = Shared::<[f32]>::new_slice(comptime!(4 * dim));
        #[unroll]
        for j in 0..4 {
            partials[plane_index * dim + lane * 4 + j] = sums[j];
        }
        sync_cube();
        (partials[d] + partials[dim + d]) + (partials[2 * dim + d] + partials[3 * dim + d])
    } else {
        let mut sums = Array::<f32>::new(4usize);
        #[unroll]
        for i in 0..4 {
            sums[i] = 0.0f32;
        }
        if stripe < stripes {
            for key in range_stepped(start + stripe, end, comptime!(4 * stripes)) {
                #[unroll]
                for i in 0..4 {
                    let key = key + i * stripes;
                    if key < end {
                        let w = weights[key - start];
                        if w != 0.0f32 {
                            let slot = key_slot(
                                key,
                                token,
                                query,
                                key_start,
                                layout.capacity,
                                indices,
                                power_of_two,
                            );
                            sums[i] += w * f32::cast_from(v[(cache_row + slot) * dim + d]);
                        }
                    }
                }
            }
        }
        let mut total = (sums[0] + sums[1]) + (sums[2] + sums[3]);
        if comptime!(stripes > 1) {
            let mut partial = Shared::<[f32]>::new_slice(threads);
            partial[thread] = total;
            sync_cube();
            if thread < dim {
                #[unroll]
                for i in 1..stripes {
                    total += partial[i * dim + thread];
                }
            }
        }
        total
    };
    if thread < dim {
        if parts > 1 {
            output[partial_offset(block, dim, aligned) + thread] = total;
        } else {
            let mut denominator = 0.0f32;
            #[unroll]
            for i in 0..planes {
                denominator += subtotals[i];
            }
            output[row * dim + thread] = select(denominator > 0.0f32, total / denominator, 0.0f32);
        }
    }
    if thread == 0 && parts > 1 {
        let mut denominator = 0.0f32;
        #[unroll]
        for i in 0..planes {
            denominator += subtotals[i];
        }
        let info = stats_offset(block, output.len(), dim, aligned);
        output[info] = maximum;
        output[info + 1] = denominator;
    }
}

#[cube(launch_unchecked)]
pub(super) fn merge(
    scratch: &Tensor<f32>,
    output: &mut Tensor<f32>,
    parts: usize,
    #[comptime] dim: usize,
    #[comptime] small_parts: usize,
    #[comptime] aligned: bool,
) {
    let row = CUBE_POS_X as usize;
    let d = UNIT_POS_X as usize;
    let start = row * parts;
    if comptime!(small_parts > 0) {
        merge_in_plane(scratch, output, row, start, small_parts, dim, aligned);
        terminate!();
    }
    let mut result = Shared::<[f32]>::new_slice(2usize);
    if d == 0 {
        let mut maximum = f32::NEG_INFINITY.runtime();
        for part in 0..parts {
            maximum = f32::max(
                maximum,
                scratch[stats_offset(start + part, scratch.len(), dim, aligned)],
            );
        }
        let mut denominator = 0.0f32;
        for part in 0..parts {
            let base = stats_offset(start + part, scratch.len(), dim, aligned);
            let weight = scratch[base + 1];
            if weight > 0.0f32 {
                denominator += weight * (scratch[base] - maximum).exp();
            }
        }
        result[0] = maximum;
        result[1] = denominator;
    }
    sync_cube();
    if d < dim {
        let maximum = result[0];
        let denominator = result[1];
        let mut sum = 0.0f32;
        if denominator > 0.0f32 {
            for part in 0..parts {
                let base = stats_offset(start + part, scratch.len(), dim, aligned);
                if scratch[base + 1] > 0.0f32 {
                    sum += scratch[partial_offset(start + part, dim, aligned) + d]
                        * (scratch[base] - maximum).exp();
                }
            }
            sum /= denominator;
        }
        output[row * dim + d] = sum;
    }
}

/// Parallelize the reads without reassociating the FP32 weighted sum.
/// Even masked partitions write all coordinates, so prefetching them is safe.
#[cube]
fn merge_values(
    scratch: &Tensor<f32>,
    weights: &Shared<[f32]>,
    first: usize,
    parts: usize,
    d: usize,
    #[comptime] dim: usize,
    #[comptime] aligned: bool,
    #[comptime] pipelined: bool,
) -> f32 {
    let mut sum = 0.0f32;
    let mut start = 0usize;
    if comptime!(pipelined) {
        // Issue independent loads together, then accumulate in the
        // original order to preserve FP32 rounding across graph replays.
        for base in range_stepped(0usize, parts / 8 * 8, 8usize) {
            let mut values = Array::<f32>::new(8usize);
            #[unroll]
            for i in 0..8 {
                values[i] = scratch[partial_offset(first + base + i, dim, aligned) + d];
            }
            #[unroll]
            for i in 0..8 {
                let w = weights[base + i];
                if w > 0.0f32 {
                    sum += values[i] * w;
                }
            }
        }
        start = parts / 8 * 8;
    }
    for p in start..parts {
        let w = weights[p];
        if w > 0.0f32 {
            sum += scratch[partial_offset(first + p, dim, aligned) + d] * w;
        }
    }
    sum
}

/// One plane per 32 output coordinates, four independent cubes per head.
/// Each plane reconstructs the original denominator tree and accumulates
/// values in partition order, without a second reduction or extra scratch.
#[cube(launch_unchecked)]
pub(super) fn merge_stripe(
    scratch: &Tensor<f32>,
    output: &mut Tensor<f32>,
    parts: usize,
    #[comptime] capacity: usize,
    #[comptime] aligned: bool,
) {
    let cube = CUBE_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let first = cube / 4 * parts;
    let d = cube % 4 * 32 + lane;
    let mut weights = Shared::<[f32]>::new_slice(capacity);
    let mut maximum = f32::NEG_INFINITY.runtime();
    for p in range_stepped(lane, parts, 32usize) {
        maximum = f32::max(
            maximum,
            scratch[stats_offset(first + p, scratch.len(), 128usize, aligned)],
        );
    }
    let maximum = plane_max(maximum);
    let mut denom = 0.0f32;
    #[unroll]
    for stripe in 0..comptime!(usize::min(capacity / 32, 4)) {
        let mut subtotal = 0.0f32;
        for p in range_stepped(lane + stripe * 32, parts, 128usize) {
            let base = stats_offset(first + p, scratch.len(), 128usize, aligned);
            let mass = scratch[base + 1];
            let w = if mass > 0.0f32 {
                (scratch[base] - maximum).exp()
            } else {
                0.0f32
            };
            weights[p] = w;
            subtotal += mass * w;
        }
        denom += plane_sum(subtotal);
    }
    sync_cube();
    let mut sum = 0.0f32;
    if denom > 0.0f32 {
        sum = merge_values(scratch, &weights, first, parts, d, 128usize, aligned, true);
        sum /= denom;
    }
    output[cube * 32 + lane] = sum;
}

/// Compute each partition's exponential once, even when the list spans
/// several subgroups. Output coordinates share the weights.
#[cube(launch_unchecked)]
pub(super) fn merge_parallel(
    scratch: &Tensor<f32>,
    output: &mut Tensor<f32>,
    parts: usize,
    #[comptime] weight_capacity: usize,
    #[comptime] dim: usize,
    #[comptime] plane: usize,
    #[comptime] pipelined: bool,
    #[comptime] aligned: bool,
) {
    let row = CUBE_POS_X as usize;
    let d = UNIT_POS_X as usize;
    let start = row * parts;
    let planes = comptime!(dim / plane);
    let mut partials = Shared::<[f32]>::new_slice(planes);
    let mut weights = Shared::<[f32]>::new_slice(weight_capacity);
    let mut maximum = f32::NEG_INFINITY.runtime();
    for p in range_stepped(d, parts, dim) {
        maximum = f32::max(
            maximum,
            scratch[stats_offset(start + p, scratch.len(), dim, aligned)],
        );
    }
    let maximum = plane_max(maximum);
    if UNIT_POS_PLANE == 0 {
        partials[PLANE_POS as usize] = maximum;
    }
    sync_cube();
    let mut maximum = f32::NEG_INFINITY.runtime();
    #[unroll]
    for i in 0..planes {
        maximum = f32::max(maximum, partials[i]);
    }
    let mut denominator = 0.0f32;
    for p in range_stepped(d, parts, dim) {
        let base = stats_offset(start + p, scratch.len(), dim, aligned);
        let subtotal = scratch[base + 1];
        let factor = if subtotal > 0.0f32 {
            (scratch[base] - maximum).exp()
        } else {
            0.0f32
        };
        weights[p] = factor;
        denominator += subtotal * factor;
    }
    let denominator = plane_sum(denominator);
    let mut subtotals = Shared::<[f32]>::new_slice(planes);
    if UNIT_POS_PLANE == 0 {
        subtotals[PLANE_POS as usize] = denominator;
    }
    sync_cube();
    let mut denominator = 0.0f32;
    #[unroll]
    for i in 0..planes {
        denominator += subtotals[i];
    }
    let mut sum = 0.0f32;
    if denominator > 0.0f32 {
        sum = merge_values(scratch, &weights, start, parts, d, dim, aligned, pipelined);
        sum /= denominator;
    }
    output[row * dim + d] = sum;
}

/// The first subgroup reduces the short list of partition statistics. All
/// output coordinates then use the same exponentials.
#[cube]
fn merge_in_plane(
    scratch: &Tensor<f32>,
    output: &mut Tensor<f32>,
    row: usize,
    start: usize,
    #[comptime] parts: usize,
    #[comptime] dim: usize,
    #[comptime] aligned: bool,
) {
    let d = UNIT_POS_X as usize;
    let mut weights = Shared::<[f32]>::new_slice(32usize);
    let mut denominator = Shared::<[f32]>::new_slice(1usize);
    if PLANE_POS == 0 {
        let mut value = f32::NEG_INFINITY.runtime();
        let mut subtotal = 0.0f32;
        if d < parts {
            let base = stats_offset(start + d, scratch.len(), dim, aligned);
            value = scratch[base];
            subtotal = scratch[base + 1];
        }
        let maximum = plane_max(value);
        let factor = if subtotal > 0.0f32 {
            (value - maximum).exp()
        } else {
            0.0f32
        };
        let total = plane_sum(subtotal * factor);
        if d < parts {
            weights[d] = factor;
        }
        if d == 0 {
            denominator[0] = total;
        }
    }
    sync_cube();
    if d < dim {
        let mut result = 0.0f32;
        if denominator[0] > 0.0f32 {
            #[unroll]
            for p in 0..parts {
                let weight = weights[p];
                if weight > 0.0f32 {
                    result += scratch[partial_offset(start + p, dim, aligned) + d] * weight;
                }
            }
            result /= denominator[0];
        }
        output[row * dim + d] = result;
    }
}

/// Online causal attention. The query planes share each loaded tile of K and V.
#[cube(launch_unchecked)]
pub(super) fn flash_prefill<K: Float>(
    q: &Tensor<f32>,
    k: &Tensor<K>,
    v: &Tensor<K>,
    output: &mut Tensor<f32>,
    layout: &Layout,
    #[comptime] dim: usize,
    #[comptime] plane: usize,
) {
    let thread = UNIT_POS_X as usize;
    let block = CUBE_POS_X as usize;
    let tiles = (layout.seq + FLASH_QUERIES - 1) / FLASH_QUERIES;
    let first = block % tiles * FLASH_QUERIES;
    let head = block / tiles % layout.heads;
    let batch = block / tiles / layout.heads;
    let token = first + thread / plane;
    let lane = thread % plane;
    let query_position = layout.position + token;
    let q_base = ((batch * layout.seq + token) * layout.heads + head) * dim;
    let cache_row =
        (batch * layout.kv_heads + head / (layout.heads / layout.kv_heads)) * layout.capacity;
    let width = comptime!(dim.div_ceil(plane));
    let scale = comptime!(1.0f32 / (dim as f32).sqrt());
    let mut query = Array::<f32>::new(width);
    let mut sums = Array::<f32>::new(width);
    #[unroll]
    for i in 0..width {
        let d = i * plane + lane;
        sums[i] = 0.0f32;
        query[i] = 0.0f32;
        if token < layout.seq && d < dim {
            query[i] = q[q_base + d];
        }
    }
    let mut start = layout.key_start;
    let first_position = layout.position + first;
    if layout.window != 0 && first_position + 1 > start + layout.window {
        start = first_position + 1 - layout.window;
    }
    let end = usize::min(
        layout.key_start + layout.keys,
        layout.position + usize::min(layout.seq, first + FLASH_QUERIES),
    );
    let mut keys = Shared::<[f32]>::new_slice(comptime!(dim * KV_TILE));
    let mut values = Shared::<[f32]>::new_slice(comptime!(dim * KV_TILE));
    let mut maximum = f32::NEG_INFINITY.runtime();
    let mut denominator = 0.0f32;
    for tile in range_stepped(start, end, KV_TILE) {
        let count = usize::min(KV_TILE, end - tile);
        for i in range_stepped(thread, count * dim, comptime!(FLASH_QUERIES * plane)) {
            let slot = (tile + i / dim) % layout.capacity;
            let offset = (cache_row + slot) * dim + i % dim;
            keys[i] = f32::cast_from(k[offset]);
            values[i] = f32::cast_from(v[offset]);
        }
        sync_cube();
        for j in 0..count {
            let key = tile + j;
            if token < layout.seq
                && key <= query_position
                && (layout.window == 0 || query_position - key < layout.window)
            {
                let mut dot = 0.0f32;
                #[unroll]
                for i in 0..width {
                    let d = i * plane + lane;
                    if d < dim {
                        dot += query[i] * keys[j * dim + d];
                    }
                }
                let score = plane_sum(dot) * scale;
                let next = f32::max(maximum, score);
                let previous = (maximum - next).exp();
                let weight = (score - next).exp();
                maximum = next;
                denominator = denominator * previous + weight;
                #[unroll]
                for i in 0..width {
                    let d = i * plane + lane;
                    if d < dim {
                        sums[i] = sums[i] * previous + weight * values[j * dim + d];
                    }
                }
            }
        }
        sync_cube();
    }
    if token < layout.seq {
        #[unroll]
        for i in 0..width {
            let d = i * plane + lane;
            if d < dim {
                output[q_base + d] = select(denominator > 0.0f32, sums[i] / denominator, 0.0f32);
            }
        }
    }
}
