//! Routed IQ1_M projections with int8 or ternary activation masks.
use super::{CubeTensor, DType, Shape, iq1m_octet, packed_words, portable};
use cubecl::prelude::*;

// One scale word followed by 32 groups of (four low planes, four high planes,
// signed sum). Each bit plane carries one eight-activation octet.
const INT8_WORDS: usize = 1 + 32 * 3;
// One scale followed by nonzero and negative masks for each 32 activations.
const TERNARY_WORDS: usize = 1 + 8 * 2;
const MAX_BLOCKS: usize = 4 * 65535;
const NONFINITE: u32 = 0x7fc00000;

#[derive(Clone, Copy)]
pub(super) enum Activations {
    Int8,
    Ternary,
}

pub(super) fn activation_mode(input: &CubeTensor) -> Option<Activations> {
    static MODE: std::sync::OnceLock<Option<Activations>> = std::sync::OnceLock::new();
    if input.meta.num_elements() / 256 > MAX_BLOCKS {
        return None;
    }
    *MODE.get_or_init(
        || match std::env::var("BURN_GGUF_METAL_IQ1M_POPCOUNT").as_deref() {
            Ok("1") => Some(Activations::Int8),
            Ok("ternary") => Some(Activations::Ternary),
            _ => None,
        },
    )
}

#[cube(launch_unchecked)]
fn pack_activation(input: &Tensor<f32>, planes: &mut Tensor<u32>) {
    let block = CUBE_POS_X as usize * 4 + UNIT_POS_X as usize / 32;
    if block >= input.len() / 256 {
        terminate!();
    }
    let lane = UNIT_POS_X as usize % 32;
    let mut x = Array::<f32>::new(8usize);
    let mut peak = 0.0f32;
    let mut invalid = false;
    #[unroll]
    for j in 0usize..8 {
        let v = input[block * 256 + lane * 8 + j];
        x[j] = v;
        let finite = (u32::reinterpret(v) & 0x7f800000u32) != 0x7f800000u32;
        invalid = invalid || !finite;
        peak = f32::max(peak, select(finite, f32::abs(v), 0.0f32));
    }
    let invalid = plane_any(invalid);
    let scale = plane_max(peak) / 127.0f32;
    let mut low = 0u32;
    let mut high = 0u32;
    let mut sum = 0i32;
    if !invalid && scale > 0.0f32 {
        #[unroll]
        for j in 0usize..8 {
            let value = f32::round(x[j] / scale);
            let q = i32::cast_from(f32::max(-127.0f32, f32::min(value, 127.0f32)));
            sum += q;
            let bits = u32::reinterpret(q);
            #[unroll]
            for p in 0usize..4 {
                let shift = u32::cast_from(p * 8 + j);
                let p = u32::cast_from(p);
                low |= ((bits >> p) & 1u32) << shift;
                high |= ((bits >> (p + 4)) & 1u32) << shift;
            }
        }
    }
    let start = block * comptime!(INT8_WORDS);
    if lane == 0 {
        planes[start] = select(invalid, comptime!(NONFINITE), u32::reinterpret(scale));
    }
    planes[start + 1 + lane * 3] = low;
    planes[start + 2 + lane * 3] = high;
    planes[start + 3 + lane * 3] = u32::reinterpret(sum);
}

#[cube(launch_unchecked)]
fn pack_ternary(input: &Tensor<f32>, masks: &mut Tensor<u32>) {
    let block = CUBE_POS_X as usize * 4 + UNIT_POS_X as usize / 32;
    if block >= input.len() / 256 {
        terminate!();
    }
    let lane = UNIT_POS_X as usize % 32;
    let mut x = Array::<f32>::new(8usize);
    let mut peak = 0.0f32;
    let mut invalid = false;
    #[unroll]
    for j in 0usize..8 {
        let v = input[block * 256 + lane * 8 + j];
        x[j] = v;
        let finite = (u32::reinterpret(v) & 0x7f800000u32) != 0x7f800000u32;
        invalid = invalid || !finite;
        peak = f32::max(peak, select(finite, f32::abs(v), 0.0f32));
    }
    let invalid = plane_any(invalid);
    let peak = plane_max(peak);
    let mut active = 0u32;
    let mut negative = 0u32;
    let mut scale = 0.0f32;
    if !invalid && peak > 0.0f32 {
        // Start with mean magnitude, then refine the threshold once to
        // the midpoint between zero and the fitted nonzero amplitude.
        let mut magnitude = Array::<f32>::new(8usize);
        let mut sum = 0.0f32;
        #[unroll]
        for j in 0usize..8 {
            // Normalize first so the sum stays bounded for large inputs.
            let v = f32::abs(x[j]) / peak;
            magnitude[j] = v;
            sum += v;
        }
        let mean = plane_sum(sum) * (1.0f32 / 256.0f32);
        let mut sum = 0.0f32;
        let mut count = 0u32;
        #[unroll]
        for j in 0usize..8 {
            if magnitude[j] >= mean && magnitude[j] > 0.0f32 {
                sum += magnitude[j];
                count += 1;
            }
        }
        let count = plane_sum(count);
        let threshold = 0.5f32 * plane_sum(sum) / f32::cast_from(u32::max(count, 1));
        let mut sum = 0.0f32;
        #[unroll]
        for j in 0usize..8 {
            if magnitude[j] > threshold {
                sum += magnitude[j];
                let bit = 1u32 << u32::cast_from(j);
                active |= bit;
                if x[j] < 0.0f32 {
                    negative |= bit;
                }
            }
        }
        let count = plane_sum(active.count_ones());
        scale = peak * (plane_sum(sum) / f32::cast_from(u32::max(count, 1)));
    }
    let start = block * comptime!(TERNARY_WORDS);
    if lane == 0 {
        masks[start] = select(invalid, comptime!(NONFINITE), u32::reinterpret(scale));
    }
    // Four adjacent lanes own the four octets of each 32-value mask.
    let shift = u32::cast_from((lane % 4) * 8);
    let a = active << shift;
    let a = a | plane_shuffle_xor(a, 1);
    let a = a | plane_shuffle_xor(a, 2);
    let n = negative << shift;
    let n = n | plane_shuffle_xor(n, 1);
    let n = n | plane_shuffle_xor(n, 2);
    if lane % 4 == 0 {
        masks[start + 1 + lane / 4 * 2] = a;
        masks[start + 2 + lane / 4 * 2] = n;
    }
}

#[cube]
fn byte_mask(lo: u32, hi: u32) -> u32 {
    // Gather the low bit from each byte into a contiguous eight-bit mask.
    let lo = ((lo & 0x01010101u32) * 0x01020408u32) >> 24;
    let hi = ((hi & 0x01010101u32) * 0x01020408u32) >> 24;
    lo | (hi << 4)
}

#[cube]
fn signed_count(plane: u32, positive: u32, negative: u32) -> i32 {
    i32::cast_from((plane & positive).count_ones())
        - i32::cast_from((plane & negative).count_ones())
}

#[cube]
fn ternary_int8_dot(low: u32, high: u32, positive: u32, negative: u32) -> i32 {
    let mut accum = 0i32;
    #[unroll]
    for p in 0usize..4 {
        let shift = u32::cast_from(p * 8);
        let l = signed_count(low >> shift, positive, negative);
        let h = signed_count(high >> shift, positive, negative);
        accum += l * comptime!(1i32 << p);
        // Signed int8 is twos complement. Its last plane has weight -128.
        accum += h * comptime!(if p == 3 { -128i32 } else { 16i32 << p });
    }
    accum
}

#[cube]
fn ternary_mask_dot(active: u32, negative: u32, w_active: u32, w_negative: u32) -> i32 {
    let overlap = active & w_active;
    let opposite = overlap & (negative ^ w_negative);
    i32::cast_from(overlap.count_ones()) - 2 * i32::cast_from(opposite.count_ones())
}

#[cube(launch_unchecked)]
fn project(
    activation: &Tensor<u32>,
    raw: &Tensor<u16>,
    tables: &Tensor<u32>,
    ids: &Tensor<i32>,
    out: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] blocks: usize,
    #[comptime] experts: usize,
    #[comptime] selected: usize,
    #[comptime] expanded: bool,
    #[comptime] ternary: bool,
) {
    let lane = UNIT_POS_X as usize % 32;
    let row0 = (CUBE_POS_X as usize * 4 + UNIT_POS_X as usize / 32) * 2;
    let route = CUBE_POS_Y as usize + CUBE_POS_Z as usize * CUBE_COUNT_Y as usize;
    if row0 >= rows || route >= ids.len() {
        terminate!();
    }
    let id = ids[route];
    if id < 0 || id >= i32::cast_from(experts) {
        if lane == 0 {
            out[route * rows + row0] = f32::reinterpret(comptime!(NONFINITE));
            if row0 + 1 < rows {
                out[route * rows + row0 + 1] = f32::reinterpret(comptime!(NONFINITE));
            }
        }
        terminate!();
    }
    let expert = usize::cast_from(id);
    let token = if comptime!(expanded) {
        route
    } else {
        route / selected
    };
    let mut first = 0.0f32;
    let mut second = 0.0f32;
    for block in 0..blocks {
        let start =
            (token * blocks + block) * comptime!(if ternary { TERNARY_WORDS } else { INT8_WORDS });
        let scale = activation[start];
        if scale == comptime!(NONFINITE) {
            first = f32::reinterpret(comptime!(NONFINITE));
            second = first;
            break;
        }
        let (low, high, sum) = if comptime!(ternary) {
            let shift = u32::cast_from((lane % 4) * 8);
            let group = start + 1 + lane / 4 * 2;
            let active = (activation[group] >> shift) & 255;
            let negative = (activation[group + 1] >> shift) & 255;
            let sum =
                i32::cast_from(active.count_ones()) - 2 * i32::cast_from(negative.count_ones());
            (active, negative, sum)
        } else {
            (
                activation[start + 1 + lane * 3],
                activation[start + 2 + lane * 3],
                i32::reinterpret(activation[start + 3 + lane * 3]),
            )
        };
        #[unroll]
        for r in 0usize..2 {
            let row = row0 + r;
            if row < rows {
                let weight_block = (expert * rows + row) * blocks + block;
                let q = iq1m_octet(raw, tables, weight_block, lane);
                let negative = byte_mask(q.lo >> 1, q.hi >> 1);
                let active = byte_mask(q.lo, q.hi);
                let dot = if comptime!(ternary) {
                    ternary_mask_dot(low, high, active, negative)
                } else {
                    ternary_int8_dot(low, high, active ^ negative, negative)
                };
                let offset = select(q.positive_delta, sum, -sum);
                let numerator = plane_sum((8 * dot + offset) * i32::cast_from(q.multiplier));
                if lane == 0 {
                    // Apply both block scales exactly once per output.
                    let base = f32::cast_from(q.base);
                    let factor = (base * 0.125f32) * f32::reinterpret(scale);
                    if r == 0 {
                        first = fma(f32::cast_from(numerator), factor, first);
                    } else {
                        second = fma(f32::cast_from(numerator), factor, second);
                    }
                }
            }
        }
    }
    if lane == 0 {
        out[route * rows + row0] = first;
        if row0 + 1 < rows {
            out[route * rows + row0 + 1] = second;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch(
    input: &CubeTensor,
    packed: &CubeTensor,
    ids: CubeTensor,
    output: &CubeTensor,
    rows: usize,
    cols: usize,
    experts: usize,
    selected: usize,
    expanded: bool,
    mode: Activations,
) {
    let blocks = input.meta.num_elements() / 256;
    let words = blocks
        * match mode {
            Activations::Int8 => INT8_WORDS,
            Activations::Ternary => TERNARY_WORDS,
        };
    let activation = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        Shape::new([words]),
        input.client.empty(words * 4),
        DType::U32,
    );
    let routes = ids.meta.num_elements();
    let gy = routes.min(65535);
    // The caller validates the original tensor sizes and grid bounds. The
    // activation workspace has one record per full 256-element input block.
    unsafe {
        let grid = CubeCount::Static(blocks.div_ceil(4) as u32, 1, 1);
        let threads = CubeDim::new_1d(128);
        match mode {
            Activations::Int8 => pack_activation::launch_unchecked(
                &input.client,
                grid,
                threads,
                input.clone().into_tensor_arg(),
                activation.clone().into_tensor_arg(),
            ),
            Activations::Ternary => pack_ternary::launch_unchecked(
                &input.client,
                grid,
                threads,
                input.clone().into_tensor_arg(),
                activation.clone().into_tensor_arg(),
            ),
        };
        project::launch_unchecked(
            &input.client,
            CubeCount::Static(
                rows.div_ceil(8) as u32,
                gy as u32,
                routes.div_ceil(gy) as u32,
            ),
            CubeDim::new_1d(128),
            activation.into_tensor_arg(),
            packed_words(packed).into_tensor_arg(),
            portable::tables(input).into_tensor_arg(),
            ids.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            rows,
            cols / 256,
            experts,
            selected,
            expanded,
            matches!(mode, Activations::Ternary),
        );
    }
}
