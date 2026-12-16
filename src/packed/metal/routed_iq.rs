//! Apple SIMD32 expert projections. Decode each packed octet once, and share
//! it across token routes to the same expert. Accumulation stays F32.
use super::{CubeTensor, DType, Shape, portable};

pub(crate) const MAX_MATRIX_ROUTES: usize = 2048;
pub(crate) const MAX_GROUPED_EXPERTS: usize = 256;
use cubecl::prelude::*;
use half::f16;

#[path = "iq1m_popcount.rs"]
mod iq1m_popcount;
#[path = "routed_wide.rs"]
mod routed_wide;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn prefill_limit(desc: crate::packed::WeightDesc, selected: usize) -> Option<usize> {
    if selected > 0
        && selected <= desc.experts
        && enabled()
        && matrix_enabled()
        && supports(desc.format.id())
        && desc.experts <= MAX_GROUPED_EXPERTS
        && desc.rows <= 4 * 65535
    {
        Some((MAX_MATRIX_ROUTES / selected).min(256))
    } else {
        None
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn can_fuse(
    gate: crate::packed::WeightDesc,
    up: crate::packed::WeightDesc,
    tokens: usize,
    selected: usize,
) -> bool {
    let (gate_format, up_format) = (gate.format.id(), up.format.id());
    enabled()
        && swiglu_enabled()
        && supports_swiglu(gate_format)
        && supports_swiglu(up_format)
        && (tokens == 1
            || batched_swiglu_enabled(
                tokens,
                selected,
                gate.experts,
                gate_format == 29 || up_format == 29,
            ))
        && selected <= 65535
        && gate.rows <= 4 * 65535
}

pub(crate) fn supports(format: u32) -> bool {
    format == 23 || supports_swiglu(format)
}

pub(crate) fn supports_swiglu(format: u32) -> bool {
    matches!(format, 16 | 18 | 29)
}

pub(crate) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BURN_GGUF_METAL_ROUTED_IQ").map_or(true, |s| s != "0"))
}

#[cube(launch_unchecked)]
fn map_routes(
    ids: &Tensor<i32>,
    map: &mut Tensor<u32>,
    out: &mut Tensor<f32>,
    #[comptime] experts: usize,
    #[comptime] rows: usize,
) {
    let expert = ABSOLUTE_POS as usize;
    if expert >= experts {
        terminate!();
    }
    let stride = ids.len() + 1;
    let mut count = 0usize;
    for i in 0..ids.len() {
        let id = ids[i];
        if id == i32::cast_from(expert) {
            map[expert * stride + 1 + count] = u32::cast_from(i);
            count += 1;
        } else if expert == 0 && (id < 0 || id >= i32::cast_from(experts)) {
            // Keep the generic path's invalid-ID behavior without writing
            // or clearing valid routes a second time.
            for r in 0..rows {
                out[i * rows + r] = f32::reinterpret(0x7fc00000u32);
            }
        }
    }
    map[expert * stride] = u32::cast_from(count);
}

// Both code words contain four byte values. For IQ1_M the bytes are signed;
// for IQ2_XXS/IQ3_XXS the separate sign mask is shared by the whole octet.
#[derive(CubeType, Clone, Copy)]
struct Octet {
    lo: u32,
    hi: u32,
    signs: u32,
    scale: f32,
    delta: f32,
}

#[derive(CubeType, Clone, Copy)]
struct Iq1mOctet {
    lo: u32,
    hi: u32,
    base: f16,
    multiplier: u32,
    positive_delta: bool,
}

#[cube]
fn iq1m_base(raw: &Tensor<u16>, block: usize) -> f16 {
    let p = block * 28;
    let s0 = u32::cast_from(raw[p + 24]);
    let s1 = u32::cast_from(raw[p + 25]);
    let s2 = u32::cast_from(raw[p + 26]);
    let s3 = u32::cast_from(raw[p + 27]);
    let bits = (s0 >> 12) | ((s1 >> 8) & 0xf0) | ((s2 >> 4) & 0xf00) | (s3 & 0xf000);
    f16::reinterpret(u16::cast_from(bits))
}

#[cube]
fn iq1m_coefficients(multiplier: u32, positive_delta: bool) -> (f16, f16, f16) {
    let multiplier = f16::cast_from(multiplier);
    // Form multiplier / 8 exactly. Explicit FMAs keep Metal fast math
    // from reassociating the coefficients with the final block-scale multiply.
    let sign = select(positive_delta, 0u16, 0x8000u16);
    let delta = f16::reinterpret((u16::reinterpret(multiplier) - 0x0c00u16) | sign);
    (
        fma(f16::cast_from(-1.0f32), multiplier, delta),
        delta,
        fma(f16::cast_from(1.0f32), multiplier, delta),
    )
}

#[cube]
fn iq1m_select(lo: u32, hi: u32, j: usize, negative: f16, zero: f16, positive: f16) -> f16 {
    let word = if j < 4 { lo } else { hi };
    let code = u8::cast_from(word >> u32::cast_from(8 * (j % 4)));
    select(code == 0, zero, select(code == 1, positive, negative))
}

#[cube]
fn iq1m_octet(raw: &Tensor<u16>, tables: &Tensor<u32>, block: usize, lane: usize) -> Iq1mOctet {
    let group = lane / 4;
    let sub = lane % 4;
    let p = block * 28;
    let scale = (u32::cast_from(raw[p + 24 + group / 2])
        >> u32::cast_from(6 * (group % 2) + 3 * (sub / 2)))
        & 7;
    let high = u32::cast_from(raw[p + 16 + group]) >> u32::cast_from(4 * sub);
    let idx = ((usize::cast_from(raw[p + 2 * group + sub / 2]) >> (8 * (sub % 2))) & 255)
        | (usize::cast_from(high & 7) << 8);
    Iq1mOctet {
        lo: tables[2 * idx],
        hi: tables[2 * idx + 1],
        base: iq1m_base(raw, block),
        multiplier: 2 * scale + 1,
        positive_delta: high & 8 == 0,
    }
}

#[cube]
fn octet(
    raw: &Tensor<u16>,
    tables: &Tensor<u32>,
    block: usize,
    lane: usize,
    #[comptime] format: u32,
) -> Octet {
    if comptime!(format == 29) {
        let q = iq1m_octet(raw, tables, block, lane);
        Octet {
            lo: q.lo,
            hi: q.hi,
            signs: 0u32,
            scale: f32::cast_from(q.base) * f32::cast_from(q.multiplier),
            delta: select(q.positive_delta, 0.125f32, -0.125f32),
        }
    } else if comptime!(format == 23) {
        let group = lane / 4;
        let p = block * 68;
        let scale = ((u32::cast_from(raw[p + 2 + group / 4]) >> u32::cast_from(4 * (group % 4)))
            & 15)
            | (((u32::cast_from(raw[p + 1]) >> u32::cast_from(2 * group)) & 3) << 4);
        let q = p + 4 + group * 8 + (lane % 2) * 4;
        let shift = u32::cast_from(4 * ((lane % 4) / 2));
        let lo = u32::cast_from(raw[q]) | (u32::cast_from(raw[q + 1]) << 16);
        let hi = u32::cast_from(raw[q + 2]) | (u32::cast_from(raw[q + 3]) << 16);
        Octet {
            lo: (lo >> shift) & 0x0f0f0f0f,
            hi: (hi >> shift) & 0x0f0f0f0f,
            signs: 0,
            scale: f32::cast_from(f16::reinterpret(raw[p]))
                * f32::cast_from(i32::cast_from(scale) - 32),
            delta: 0.0,
        }
    } else {
        let group = lane / 4;
        let sub = lane % 4;
        let p = block * comptime!(crate::packed::iq::xxs_layout(format).block_bytes / 2);
        let sign_pos = p
            + comptime!(crate::packed::iq::xxs_layout(format).sign_offset / 2)
            + comptime!(crate::packed::iq::xxs_layout(format).sign_stride / 2) * group;
        let bits = u32::cast_from(raw[sign_pos]) | (u32::cast_from(raw[sign_pos + 1]) << 16);
        let d = f32::cast_from(f16::reinterpret(raw[p]));
        let scale = (d * (0.5f32 + f32::cast_from(bits >> 28)))
            * comptime!(crate::packed::iq::xxs_layout(format).scale_factor());
        let signs = portable::sign_pattern(bits >> u32::cast_from(7 * sub));
        if comptime!(crate::packed::iq::xxs_layout(format).words_per_index == 2) {
            let id = (usize::cast_from(raw[p + 1 + 4 * group + sub / 2]) >> (8 * (sub % 2))) & 255;
            let i = comptime!(portable::IQ2XXS) + 2 * id;
            Octet {
                lo: tables[i],
                hi: tables[i + 1],
                signs,
                scale,
                delta: 0.0f32,
            }
        } else {
            let ids = usize::cast_from(raw[p + 1 + 4 * group + sub]);
            let i = comptime!(portable::IQ3XXS);
            Octet {
                lo: tables[i + (ids & 255)],
                hi: tables[i + (ids >> 8)],
                signs,
                scale,
                delta: 0.0f32,
            }
        }
    }
}

#[cube]
fn value(
    lo: u32,
    hi: u32,
    signs: u32,
    scale: f32,
    delta: f32,
    j: usize,
    #[comptime] format: u32,
) -> f32 {
    let word = if j < 4 { lo } else { hi };
    let code = (word >> u32::cast_from(8 * (j % 4))) & 255;
    if comptime!(format == 29) {
        scale * (f32::cast_from(i8::reinterpret(u8::cast_from(code))) + delta)
    } else if comptime!(format == 23) {
        scale * portable::iq4_value(code)
    } else {
        let v = scale * f32::cast_from(code);
        select(signs & (1u32 << u32::cast_from(j)) == 0, v, -v)
    }
}

// Accumulate on the small codebook values first. IQ1_M has an additional
// per-octet offset. Its activation sum is shared by adjacent output rows and
// (for fused SwiGLU) reused by gate and up even if their formats differ.
#[cube]
fn code8(lo: u32, hi: u32, signs: u32, j: usize, #[comptime] format: u32) -> f32 {
    let word = if j < 4 { lo } else { hi };
    let b = (word >> u32::cast_from(8 * (j % 4))) & 255;
    if comptime!(format == 29) {
        f32::cast_from(i8::reinterpret(u8::cast_from(b)))
    } else if comptime!(format == 23) {
        portable::iq4_value(b)
    } else {
        let v = f32::cast_from(b);
        select(signs & (1u32 << u32::cast_from(j)) == 0, v, -v)
    }
}

#[cube]
fn decoded_codebook_dot(
    raw: &Tensor<u16>,
    tables: &Tensor<u32>,
    block: usize,
    group: usize,
    x: &Array<f32>,
    sx: &Array<f32>,
    #[comptime] format: u32,
) -> f32 {
    let mut result = 0.0f32;
    if comptime!(format == 29) {
        // One lane owns 32 coordinates: four codebook entries share one
        // packed metadata group and two scale multipliers. The base block
        // scale is applied only after the two 16-coordinate partial dots.
        let p = block * 28;
        let s0 = u32::cast_from(raw[p + 24]);
        let s1 = u32::cast_from(raw[p + 25]);
        let s2 = u32::cast_from(raw[p + 26]);
        let s3 = u32::cast_from(raw[p + 27]);
        let bits = (s0 >> 12) | ((s1 >> 8) & 0xf0) | ((s2 >> 4) & 0xf00) | (s3 & 0xf000);
        let d = f32::cast_from(f16::reinterpret(u16::cast_from(bits)));
        let scale_pair = u32::cast_from(raw[p + 24 + group / 2]) >> u32::cast_from(6 * (group % 2));
        let high = u32::cast_from(raw[p + 16 + group]);
        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        #[unroll]
        for t in 0usize..4 {
            let h = high >> u32::cast_from(4 * t);
            let low = u32::cast_from(raw[p + 2 * group + t / 2]) >> u32::cast_from(8 * (t % 2));
            let index = usize::cast_from((low & 255) | ((h & 7) << 8));
            let lo = tables[2 * index];
            let hi = tables[2 * index + 1];
            let mut local = 0.0f32;
            #[unroll]
            for j in 0usize..8 {
                local += x[t * 8 + j] * code8(lo, hi, 0u32, j, format);
            }
            let off = select(h & 8 == 0, 0.125f32, -0.125f32);
            local += sx[t] * off;
            if t < 2 {
                d0 += local;
            } else {
                d1 += local;
            }
        }
        result = d
            * (d0 * f32::cast_from(2 * (scale_pair & 7) + 1)
                + d1 * f32::cast_from(2 * ((scale_pair >> 3) & 7) + 1));
    } else {
        #[unroll]
        for t in 0usize..4 {
            let q = octet(raw, tables, block, group * 4 + t, format);
            let mut local = 0.0f32;
            #[unroll]
            for j in 0usize..8 {
                local += x[t * 8 + j] * code8(q.lo, q.hi, q.signs, j, format);
            }
            result += local * q.scale;
        }
    }
    result
}

#[cube(launch_unchecked)]
fn project_codebook<N: Size>(
    input: &Tensor<Vector<f32, N>>,
    raw: &Tensor<u16>,
    up: &Tensor<u16>,
    tables: &Tensor<u32>,
    ids: &Tensor<i32>,
    map: &Tensor<u32>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] up_format: u32,
    #[comptime] fused: bool,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] experts: usize,
    #[comptime] selected: usize,
    #[comptime] expanded: bool,
    #[comptime] row_tile: usize,
    #[comptime] vectorized: bool,
    #[comptime] skip_matrix: bool,
) {
    let lane = UNIT_POS_X as usize % 32;
    let row0 = (CUBE_POS_X as usize * 4 + UNIT_POS_X as usize / 32) * row_tile;
    if row0 >= rows {
        terminate!();
    }
    let mut route = CUBE_POS_Y as usize + CUBE_POS_Z as usize * CUBE_COUNT_Y as usize;
    let id = if comptime!(skip_matrix) {
        // A sparse expert has at most three routes. Bounding the grid by
        // expert and slot avoids launching one empty tile per dense route.
        let expert = CUBE_POS_Y as usize;
        let slot = CUBE_POS_Z as usize;
        let base = expert * (ids.len() + 1);
        let count = usize::cast_from(map[base]);
        if count >= 4 || slot >= count {
            terminate!();
        }
        route = usize::cast_from(map[base + 1 + slot]);
        i32::cast_from(expert)
    } else {
        if route >= ids.len() {
            terminate!();
        }
        let id = ids[route];
        if id < 0 || id >= i32::cast_from(experts) {
            #[unroll]
            for r in 0..row_tile {
                if lane == 0 && row0 + r < rows {
                    out[route * rows + row0 + r] = f32::reinterpret(0x7fc00000u32);
                }
            }
            terminate!();
        }
        id
    };
    let token = if comptime!(expanded) {
        route
    } else {
        route / selected
    };
    let mut left = Array::<f32>::new(row_tile);
    let mut right = Array::<f32>::new(row_tile);
    #[unroll]
    for r in 0..row_tile {
        left[r] = 0.0f32;
        right[r] = 0.0f32;
    }
    let mut i = lane;
    while i < cols / 32 {
        let mut x = Array::<f32>::new(32usize);
        let mut sx = Array::<f32>::new(4usize);
        #[unroll]
        for t in 0usize..4 {
            let mut sum = 0.0f32;
            let offset = token * cols + i * 32 + t * 8;
            if comptime!(vectorized) {
                let lo = input[offset / 4];
                let hi = input[offset / 4 + 1];
                #[unroll]
                for j in 0usize..4 {
                    x[t * 8 + j] = lo.extract(j);
                    x[t * 8 + 4 + j] = hi.extract(j);
                    if comptime!(format == 29 || (fused && up_format == 29)) {
                        sum += lo.extract(j) + hi.extract(j);
                    }
                }
            } else {
                #[unroll]
                for j in 0usize..8 {
                    let a = input[offset + j].extract(0usize);
                    x[t * 8 + j] = a;
                    if comptime!(format == 29 || (fused && up_format == 29)) {
                        sum += a;
                    }
                }
            }
            sx[t] = sum;
        }
        #[unroll]
        for r in 0..row_tile {
            let row = row0 + r;
            if row < rows {
                let block = (usize::cast_from(id) * rows + row) * (cols / 256) + i / 8;
                left[r] += decoded_codebook_dot(raw, tables, block, i % 8, &x, &sx, format);
                if comptime!(fused) {
                    right[r] += decoded_codebook_dot(up, tables, block, i % 8, &x, &sx, up_format);
                }
            }
        }
        i += 32;
    }
    #[unroll]
    for r in 0..row_tile {
        let g = plane_sum(left[r]);
        let result = if comptime!(fused) {
            let u = plane_sum(right[r]);
            (g / (1.0f32 + f32::exp(-g))) * u
        } else {
            g
        };
        if lane == 0 && row0 + r < rows {
            out[route * rows + row0 + r] = result;
        }
    }
}

fn factored_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("BURN_GGUF_METAL_IQ_FACTORED").is_ok_and(|s| s == "1" || s == "scalar")
    })
}

#[allow(clippy::too_many_arguments)]
fn launch_codebook(
    input: &CubeTensor,
    raw: &CubeTensor,
    up: Option<(&CubeTensor, u32)>,
    ids: CubeTensor,
    map: Option<CubeTensor>,
    output: &CubeTensor,
    format: u32,
    rows: usize,
    cols: usize,
    experts: usize,
    selected: usize,
    expanded: bool,
) {
    let routes = ids.meta.num_elements();
    let gy = routes.min(65535);
    // Read two output rows per SIMD, reusing each activation packet. An
    // independent row tile remains preferable for very narrow projections.
    let row_tile = if rows >= 64 { 2 } else { 1 };
    let (up_raw, up_format) = up.unwrap_or((raw, format));
    let skip_matrix = map.is_some();
    let map = map.unwrap_or_else(|| {
        CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            Shape::new([1]),
            input.client.empty(4),
            DType::U32,
        )
    });
    // The originating packed op checked layout and buffer bounds; kernel
    // threads guard partial rows and invalid route IDs.
    static SCALAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let scalar = *SCALAR
        .get_or_init(|| std::env::var("BURN_GGUF_METAL_IQ_FACTORED").as_deref() == Ok("scalar"));
    let gx = rows.div_ceil(4 * row_tile) as u32;
    let grid = if skip_matrix {
        CubeCount::Static(gx, experts as u32, 3)
    } else {
        CubeCount::Static(gx, gy as u32, routes.div_ceil(gy) as u32)
    };
    macro_rules! launch {
        ($n:expr, $vec:expr) => {
            project_codebook::launch_unchecked(
                &input.client,
                grid,
                CubeDim::new_1d(128),
                $n,
                input.clone().into_tensor_arg(),
                packed_words(raw).into_tensor_arg(),
                packed_words(up_raw).into_tensor_arg(),
                portable::tables(input).into_tensor_arg(),
                ids.into_tensor_arg(),
                map.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                format,
                up_format,
                up.is_some(),
                rows,
                cols,
                experts,
                selected,
                expanded,
                row_tile,
                $vec,
                skip_matrix,
            )
        };
    }
    // Each token row is a multiple of 256 floats and the contiguous buffer
    // is GPU binding-aligned, so a float4 load cannot cross the input row.
    unsafe {
        if scalar {
            launch!(1, false);
        } else {
            launch!(4, true);
        }
    }
}

#[cube]
fn matrix_tile_sync(#[comptime] threads: usize) {
    if comptime!(threads == 32) {
        sync_plane();
    } else {
        sync_cube();
    }
}

#[cube]
pub(super) fn routed_matrix_accumulator() -> cmma::Matrix<f32> {
    cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    )
}

// Grouped prefill: stage packed weights into a threadgroup-local tile,
// then multiply with FP32 accumulation on the SIMD-group matrix units. No dense weights
// are allocated in device memory.
#[cube(launch_unchecked)]
fn project_matrix<F: Float>(
    input: &Tensor<f32>,
    raw: &Tensor<u16>,
    tables: &Tensor<u32>,
    map: &Tensor<u32>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] selected: usize,
    stride: u32,
    #[comptime] expanded: bool,
    #[comptime] iq1m_half_decode: bool,
    #[comptime] threads: usize,
    #[comptime] route_tiles: usize,
    #[comptime] private_results: bool,
    #[comptime] short_only: bool,
) {
    let expert = CUBE_POS_Y as usize;
    let stride = usize::cast_from(stride);
    let count = usize::cast_from(map[expert * stride]);
    if count < 4 || (comptime!(short_only) && count > 8) {
        terminate!();
    }
    let tile_rows = comptime!(threads / 4);
    let a_size = comptime!(256 * route_tiles);
    let result_size = comptime!(8 * tile_rows);
    let result_stride = comptime!(if private_results { 8usize } else { tile_rows });
    let result_plane_stride = comptime!(if private_results { 64usize } else { 8usize });
    let result_row_stride = comptime!(if private_results { 8usize } else { 0usize });
    let row0 = CUBE_POS_X as usize * tile_rows;
    let lane = UNIT_POS_X as usize;
    let plane = lane / 32;
    let mut a = Shared::<[F]>::new_slice(a_size);
    let mut b = Shared::<[F]>::new_slice(threads * 8);
    let mut result = Shared::<[f32]>::new_slice(result_size);
    let mut route_base = 0usize;
    while route_base < count {
        let acc = routed_matrix_accumulator();
        let acc_extra = routed_matrix_accumulator();
        let second_tile = route_base + 8 < count;
        for block in 0..cols / 32 {
            #[unroll]
            for step in 0usize..a_size / threads {
                let i = lane + step * threads;
                if comptime!(route_tiles == 2) && i >= 256 && !second_tile {
                    continue;
                }
                let t = route_base + i / 32;
                a[i] = F::cast_from(if t < count {
                    let route = usize::cast_from(map[expert * stride + 1 + t]);
                    let token = if comptime!(expanded) {
                        route
                    } else {
                        route / selected
                    };
                    input[token * cols + block * 32 + i % 32]
                } else {
                    0.0f32
                });
            }
            let row = row0 + lane / 4;
            if row < rows {
                let weight_block = (expert * rows + row) * (cols / 256) + block / 8;
                let octet_lane = (block % 8) * 4 + lane % 4;
                if comptime!(iq1m_half_decode) {
                    let q = iq1m_octet(raw, tables, weight_block, octet_lane);
                    let (negative, zero, positive) =
                        iq1m_coefficients(q.multiplier, q.positive_delta);
                    let negative = q.base * negative;
                    let zero = q.base * zero;
                    let positive = q.base * positive;
                    #[unroll]
                    for j in 0usize..8 {
                        b[lane * 8 + j] =
                            F::cast_from(iq1m_select(q.lo, q.hi, j, negative, zero, positive));
                    }
                } else {
                    let q = octet(raw, tables, weight_block, octet_lane, format);
                    #[unroll]
                    for j in 0usize..8 {
                        b[lane * 8 + j] =
                            F::cast_from(value(q.lo, q.hi, q.signs, q.scale, q.delta, j, format));
                    }
                }
            } else {
                #[unroll]
                for j in 0usize..8 {
                    b[lane * 8 + j] = F::cast_from(0.0f32);
                }
            }
            matrix_tile_sync(threads);
            #[unroll]
            for k in 0usize..4 {
                let k = k * 8;
                let ma = cmma::Matrix::<F>::from_slice(
                    cmma::MatrixIdent::A,
                    8usize,
                    8usize,
                    8usize,
                    cmma::MatrixLayout::RowMajor,
                    &a[k..a_size],
                    32,
                );
                let mb = cmma::Matrix::<F>::from_slice(
                    cmma::MatrixIdent::B,
                    8usize,
                    8usize,
                    8usize,
                    cmma::MatrixLayout::ColMajor,
                    &b[plane * 256 + k..threads * 8],
                    32,
                );
                cmma::execute(&ma, &mb, &acc, &acc);
                if comptime!(route_tiles == 2) && second_tile {
                    let ma_extra = cmma::Matrix::<F>::from_slice(
                        cmma::MatrixIdent::A,
                        8usize,
                        8usize,
                        8usize,
                        cmma::MatrixLayout::RowMajor,
                        &a[256 + k..a_size],
                        32,
                    );
                    cmma::execute(&ma_extra, &mb, &acc_extra, &acc_extra);
                }
            }
            matrix_tile_sync(threads);
        }
        #[unroll]
        for tile in 0usize..route_tiles {
            if tile == 0 || second_tile {
                let result_offset = plane * result_plane_stride;
                if tile == 0 {
                    cmma::store(
                        &mut result[result_offset..result_size],
                        &acc,
                        comptime!(result_stride as u32),
                        cmma::MatrixLayout::RowMajor,
                    );
                } else {
                    cmma::store(
                        &mut result[result_offset..result_size],
                        &acc_extra,
                        comptime!(result_stride as u32),
                        cmma::MatrixLayout::RowMajor,
                    );
                }
                // Metal's matrix store already synchronizes the writing SIMD
                // group. Other groups need a barrier before reading its rows.
                if comptime!(threads != 32 && !private_results) {
                    sync_cube();
                }
                #[unroll]
                for step in 0usize..2 {
                    let i: usize = if comptime!(private_results) {
                        lane % 32usize + step * 32usize
                    } else {
                        lane + step * threads
                    };
                    let t = route_base + tile * 8 + i / result_stride;
                    let row = row0 + i % result_stride + result_row_stride * plane;
                    if t < count && row < rows {
                        let route = usize::cast_from(map[expert * stride + 1 + t]);
                        let index: usize = if comptime!(private_results) {
                            result_offset + i
                        } else {
                            i
                        };
                        out[route * rows + row] = result[index];
                    }
                }
                if comptime!(private_results) {
                    sync_plane();
                } else {
                    matrix_tile_sync(threads);
                }
            }
        }
        route_base += 8 * route_tiles;
    }
}

// Build the exact FP16 values of multiplier * (ternary code +/- 1/8)
// without the base scale. Each FP32 partial covers one packed 256-weight
// block, with a different scale for each output column of the fragment.
#[cube(launch_unchecked)]
fn project_matrix_iq1m_factored(
    input: &Tensor<f32>,
    raw: &Tensor<u16>,
    tables: &Tensor<u32>,
    map: &Tensor<u32>,
    out: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] selected: usize,
    stride: u32,
    #[comptime] expanded: bool,
) {
    let expert = CUBE_POS_Y as usize;
    let map_start = expert * usize::cast_from(stride);
    let count = usize::cast_from(map[map_start]);
    if count < 4 {
        terminate!();
    }
    let row0 = CUBE_POS_X as usize * 32;
    let lane = UNIT_POS_X as usize;
    let simd_lane = lane % 32;
    let plane = lane / 32;
    let weight_row = row0 + lane / 4;
    let out_row = row0 + plane * 8 + simd_lane % 8;
    let blocks = comptime!(cols / 256);
    let mut a = Shared::<[f16]>::new_slice(256usize);
    let mut b = Shared::<[f16]>::new_slice(1024usize);
    let mut partial = Shared::<[f32]>::new_slice(256usize);
    let mut route_base = 0usize;
    while route_base < count {
        let mut low = 0.0f32;
        let mut high = 0.0f32;
        for packed in 0..blocks {
            let acc = routed_matrix_accumulator();
            for chunk in 0usize..8 {
                #[unroll]
                for step in 0usize..2 {
                    let i = lane + step * 128;
                    let t = route_base + i / 32;
                    a[i] = f16::cast_from(if t < count {
                        let route = usize::cast_from(map[map_start + 1 + t]);
                        let token = if comptime!(expanded) {
                            route
                        } else {
                            route / selected
                        };
                        input[token * cols + packed * 256 + chunk * 32 + i % 32]
                    } else {
                        0.0f32
                    });
                }
                if weight_row < rows {
                    let q = iq1m_octet(
                        raw,
                        tables,
                        (expert * rows + weight_row) * blocks + packed,
                        chunk * 4 + lane % 4,
                    );
                    let (negative, zero, positive) =
                        iq1m_coefficients(q.multiplier, q.positive_delta);
                    #[unroll]
                    for j in 0usize..8 {
                        b[lane * 8 + j] = iq1m_select(q.lo, q.hi, j, negative, zero, positive);
                    }
                } else {
                    #[unroll]
                    for j in 0usize..8 {
                        b[lane * 8 + j] = f16::cast_from(0.0f32);
                    }
                }
                sync_cube();
                #[unroll]
                for k in 0usize..4 {
                    let k = k * 8;
                    let ma = cmma::Matrix::<f16>::from_slice(
                        cmma::MatrixIdent::A,
                        8usize,
                        8usize,
                        8usize,
                        cmma::MatrixLayout::RowMajor,
                        &a[k..256],
                        32,
                    );
                    let mb = cmma::Matrix::<f16>::from_slice(
                        cmma::MatrixIdent::B,
                        8usize,
                        8usize,
                        8usize,
                        cmma::MatrixLayout::ColMajor,
                        &b[plane * 256 + k..1024],
                        32,
                    );
                    cmma::execute(&ma, &mb, &acc, &acc);
                }
                sync_cube();
            }
            // The Metal store synchronizes its SIMD group. Scratch is
            // private to that group, so the merge needs no cube barrier.
            cmma::store(
                &mut partial[plane * 64..256],
                &acc,
                8,
                cmma::MatrixLayout::RowMajor,
            );
            let mut scale = 0.0f32;
            if simd_lane < 8 && out_row < rows {
                scale = f32::cast_from(iq1m_base(raw, (expert * rows + out_row) * blocks + packed));
            }
            let scale = plane_shuffle(scale, u32::cast_from(simd_lane % 8));
            let i = plane * 64 + simd_lane;
            low = fma(partial[i], scale, low);
            high = fma(partial[i + 32], scale, high);
            sync_plane();
        }
        let t = route_base + simd_lane / 8;
        if out_row < rows && t < count {
            let route = usize::cast_from(map[map_start + 1 + t]);
            out[route * rows + out_row] = low;
            if t + 4 < count {
                let route = usize::cast_from(map[map_start + 1 + t + 4]);
                out[route * rows + out_row] = high;
            }
        }
        route_base += 8;
    }
}

// Pair gate and up in one grouped projection. Tile activation and route
// indexing are shared, and the only global write is the SiLU product.
#[cube(launch_unchecked)]
fn project_swiglu_matrix(
    input: &Tensor<f32>,
    raw: &Tensor<u16>,
    up: &Tensor<u16>,
    tables: &Tensor<u32>,
    map: &Tensor<u32>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] up_format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] selected: usize,
    stride: u32,
) {
    let expert = CUBE_POS_Y as usize;
    let stride = usize::cast_from(stride);
    let count = usize::cast_from(map[expert * stride]);
    if count < 4 {
        terminate!();
    }
    let row0 = CUBE_POS_X as usize * 32;
    let lane = UNIT_POS_X as usize;
    let plane = lane / 32;
    let mut a = Shared::<[f32]>::new_slice(256usize);
    let mut b = Shared::<[f32]>::new_slice(1024usize);
    let mut bu = Shared::<[f32]>::new_slice(1024usize);
    let mut result = Shared::<[f32]>::new_slice(256usize);
    let mut result_up = Shared::<[f32]>::new_slice(256usize);
    let mut route_base = 0usize;
    while route_base < count {
        let acc = cmma::Matrix::<f32>::from_value(
            cmma::MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            cmma::MatrixLayout::Undefined,
            0.0f32,
        );
        let acc_up = cmma::Matrix::<f32>::from_value(
            cmma::MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            cmma::MatrixLayout::Undefined,
            0.0f32,
        );
        for block in 0..cols / 32 {
            #[unroll]
            for step in 0usize..2 {
                let i = lane + step * 128;
                let t = route_base + i / 32;
                a[i] = if t < count {
                    let route = usize::cast_from(map[expert * stride + 1 + t]);
                    let token = route / selected;
                    input[token * cols + block * 32 + i % 32]
                } else {
                    0.0f32
                };
            }
            let row = row0 + lane / 4;
            if row < rows {
                let index = (expert * rows + row) * (cols / 256) + block / 8;
                let lane_in_block = (block % 8) * 4 + lane % 4;
                let g = octet(raw, tables, index, lane_in_block, format);
                let u = octet(up, tables, index, lane_in_block, up_format);
                #[unroll]
                for j in 0usize..8 {
                    b[lane * 8 + j] = value(g.lo, g.hi, g.signs, g.scale, g.delta, j, format);
                    bu[lane * 8 + j] = value(u.lo, u.hi, u.signs, u.scale, u.delta, j, up_format);
                }
            } else {
                #[unroll]
                for j in 0usize..8 {
                    b[lane * 8 + j] = 0.0f32;
                    bu[lane * 8 + j] = 0.0f32;
                }
            }
            sync_cube();
            #[unroll]
            for k in 0usize..4 {
                let k = k * 8;
                let ma = cmma::Matrix::<f32>::from_slice(
                    cmma::MatrixIdent::A,
                    8usize,
                    8usize,
                    8usize,
                    cmma::MatrixLayout::RowMajor,
                    &a[k..256],
                    32,
                );
                let mb = cmma::Matrix::<f32>::from_slice(
                    cmma::MatrixIdent::B,
                    8usize,
                    8usize,
                    8usize,
                    cmma::MatrixLayout::ColMajor,
                    &b[plane * 256 + k..1024],
                    32,
                );
                cmma::execute(&ma, &mb, &acc, &acc);
                let mu = cmma::Matrix::<f32>::from_slice(
                    cmma::MatrixIdent::B,
                    8usize,
                    8usize,
                    8usize,
                    cmma::MatrixLayout::ColMajor,
                    &bu[plane * 256 + k..1024],
                    32,
                );
                cmma::execute(&ma, &mu, &acc_up, &acc_up);
            }
            sync_cube();
        }
        cmma::store(
            &mut result[plane * 8..256],
            &acc,
            32,
            cmma::MatrixLayout::RowMajor,
        );
        cmma::store(
            &mut result_up[plane * 8..256],
            &acc_up,
            32,
            cmma::MatrixLayout::RowMajor,
        );
        sync_cube();
        #[unroll]
        for step in 0usize..2 {
            let i = lane + step * 128;
            let t = route_base + i / 32;
            let row = row0 + i % 32;
            if t < count && row < rows {
                let route = usize::cast_from(map[expert * stride + 1 + t]);
                let g = result[i];
                out[route * rows + row] = (g / (1.0f32 + f32::exp(-g))) * result_up[i];
            }
        }
        sync_cube();
        route_base += 8;
    }
}

fn iq1m_half_decode_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BURN_GGUF_METAL_IQ1M_FP16_DECODE").as_deref() == Ok("1"))
}

fn iq1m_factored_matrix_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("BURN_GGUF_METAL_IQ1M_FACTORED_MATRIX").as_deref() == Ok("1"))
}

fn iq1m_matrix_tile() -> (usize, usize, bool) {
    static TILE: std::sync::OnceLock<(usize, usize, bool)> = std::sync::OnceLock::new();
    *TILE.get_or_init(
        || match std::env::var("BURN_GGUF_METAL_IQ1M_MATRIX_TILE").as_deref() {
            Ok("simd32") => (32, 1, false),
            Ok("routes16") => (128, 2, false),
            Ok("simd32_routes16") => (32, 2, false),
            Ok("local_results") => (128, 1, true),
            Ok("local_results_routes16") => (128, 2, true),
            _ => (128, 1, false),
        },
    )
}

pub(crate) fn matrix_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("BURN_GGUF_METAL_ROUTED_MATRIX").map_or(true, |s| s != "0"))
}

#[cube(launch_unchecked)]
fn project(
    input: &Tensor<f32>,
    raw: &Tensor<u16>,
    tables: &Tensor<u32>,
    ids: &Tensor<i32>,
    map: &Tensor<u32>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] experts: usize,
    #[comptime] selected: usize,
    #[comptime] expanded: bool,
    #[comptime] grouped: bool,
    #[comptime] matrix: bool,
    #[comptime] matrix_min_routes: usize,
    #[comptime] tile: usize,
) {
    let lane = UNIT_POS_X as usize % 32;
    let plane = UNIT_POS_X as usize / 32;
    let row = CUBE_POS_X as usize * 4 + plane;
    if row >= rows {
        terminate!();
    }
    let y = CUBE_POS_Y as usize + CUBE_POS_Z as usize * CUBE_COUNT_Y as usize;
    let mut count = 1usize;
    let expert = if comptime!(grouped) {
        let n = ids.len() + 1;
        count = usize::cast_from(map[y * n]);
        if comptime!(matrix) && count >= matrix_min_routes {
            terminate!();
        }
        y
    } else {
        if y >= ids.len() {
            terminate!();
        }
        let id = ids[y];
        if id < 0 || id >= i32::cast_from(experts) {
            if lane == 0 {
                out[y * rows + row] = f32::reinterpret(0x7fc00000u32);
            }
            terminate!();
        }
        usize::cast_from(id)
    };
    let blocks = comptime!(cols / 256);
    let first = (expert * rows + row) * blocks;
    let mut offset = 0usize;
    while offset < count {
        let mut routes = Array::<usize>::new(tile);
        let mut token_offsets = Array::<usize>::new(tile);
        #[unroll]
        for t in 0..tile {
            if offset + t < count {
                let route = if comptime!(grouped) {
                    usize::cast_from(map[expert * (ids.len() + 1) + 1 + offset + t])
                } else {
                    y
                };
                routes[t] = route;
                token_offsets[t] = if comptime!(expanded) {
                    route * cols
                } else {
                    route / selected * cols
                };
            }
        }
        let mut sums = Array::<f32>::new(tile);
        #[unroll]
        for t in 0..tile {
            sums[t] = 0.0f32;
        }
        for b in 0..blocks {
            let q = octet(raw, tables, first + b, lane, format);
            let k = b * 256 + lane * 8;
            #[unroll]
            for j in 0usize..8 {
                let w = value(q.lo, q.hi, q.signs, q.scale, q.delta, j, format);
                #[unroll]
                for t in 0..tile {
                    if offset + t < count {
                        sums[t] += input[token_offsets[t] + k + j] * w;
                    }
                }
            }
        }
        #[unroll]
        for t in 0..tile {
            let dot = plane_sum(sums[t]);
            if lane == 0 && offset + t < count {
                out[routes[t] * rows + row] = dot;
            }
        }
        offset += tile;
    }
}

// Fused single-token experts: each SIMD-group loads one activation octet
// for both projections and writes only the SiLU product.
#[cube(launch_unchecked)]
fn project_swiglu(
    input: &Tensor<f32>,
    gate: &Tensor<u16>,
    up: &Tensor<u16>,
    tables: &Tensor<u32>,
    ids: &Tensor<i32>,
    out: &mut Tensor<f32>,
    #[comptime] gate_format: u32,
    #[comptime] up_format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] experts: usize,
) {
    let lane = UNIT_POS_X as usize % 32;
    let row = CUBE_POS_X as usize * 4 + UNIT_POS_X as usize / 32;
    let route = CUBE_POS_Y as usize;
    if row >= rows {
        terminate!();
    }
    let id = ids[route];
    if id < 0 || id >= i32::cast_from(experts) {
        if lane == 0 {
            out[route * rows + row] = f32::reinterpret(0x7fc00000u32);
        }
        terminate!();
    }
    let blocks = comptime!(cols / 256);
    let first = (usize::cast_from(id) * rows + row) * blocks;
    let mut g = 0.0f32;
    let mut u = 0.0f32;
    for b in 0..blocks {
        let qg = octet(gate, tables, first + b, lane, gate_format);
        let qu = octet(up, tables, first + b, lane, up_format);
        let x0 = b * 256 + lane * 8;
        #[unroll]
        for j in 0usize..8 {
            let x = input[x0 + j];
            g += x * value(qg.lo, qg.hi, qg.signs, qg.scale, qg.delta, j, gate_format);
            u += x * value(qu.lo, qu.hi, qu.signs, qu.scale, qu.delta, j, up_format);
        }
    }
    let g = plane_sum(g);
    let u = plane_sum(u);
    if lane == 0 {
        out[route * rows + row] = (g / (1.0f32 + f32::exp(-g))) * u;
    }
}

fn packed_words(packed: &CubeTensor) -> CubeTensor {
    CubeTensor::new_contiguous(
        packed.client.clone(),
        packed.device.clone(),
        Shape::new([packed.meta.num_elements() / 2]),
        packed.handle.clone(),
        DType::U16,
    )
}

pub(crate) fn swiglu_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("BURN_GGUF_METAL_ROUTED_SWIGLU").map_or(true, |s| s != "0"))
}

pub(crate) fn batched_swiglu_enabled(
    tokens: usize,
    selected: usize,
    experts: usize,
    has_iq1m: bool,
) -> bool {
    static ENABLED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ENABLED
        .get_or_init(|| {
            std::env::var("BURN_GGUF_METAL_BATCH_SWIGLU")
                .ok()
                .map(|v| v == "1")
        })
        .unwrap_or(has_iq1m && tokens <= 32)
        && tokens >= 2
        && tokens
            .checked_mul(selected)
            .is_some_and(|n| n <= MAX_MATRIX_ROUTES)
        && experts <= MAX_GROUPED_EXPERTS
        && matrix_enabled()
        && !super::fp16_operands()
}

#[allow(clippy::too_many_arguments)]
fn launch_batched_swiglu(
    input: &CubeTensor,
    gate: &CubeTensor,
    up: &CubeTensor,
    ids: CubeTensor,
    output: &CubeTensor,
    format: u32,
    up_format: u32,
    rows: usize,
    cols: usize,
    experts: usize,
) {
    let [_, selected]: [usize; 2] = ids.meta.shape().as_slice().try_into().unwrap();
    let routes = ids.meta.num_elements();
    assert!(routes <= MAX_MATRIX_ROUTES && experts <= MAX_GROUPED_EXPERTS);
    let map = if super::supports_matrix(input, cubecl::ir::FloatKind::F32) {
        let words = experts * (routes + 1);
        let map = CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            Shape::new([words]),
            input.client.empty(words * 4),
            DType::U32,
        );
        // Reuse the exact same route map for gate and up, and leave sparse
        // experts to the fused vector fallback.
        unsafe {
            map_routes::launch_unchecked(
                &input.client,
                CubeCount::Static(experts.div_ceil(128) as u32, 1, 1),
                CubeDim::new_1d(128),
                ids.clone().into_tensor_arg(),
                map.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                experts,
                rows,
            );
            project_swiglu_matrix::launch_unchecked(
                &input.client,
                CubeCount::Static(rows.div_ceil(32) as u32, experts as u32, 1),
                CubeDim::new_1d(128),
                input.clone().into_tensor_arg(),
                packed_words(gate).into_tensor_arg(),
                packed_words(up).into_tensor_arg(),
                portable::tables(input).into_tensor_arg(),
                map.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                format,
                up_format,
                rows,
                cols,
                selected,
                (routes + 1) as u32,
            );
        }
        Some(map)
    } else {
        None
    };
    launch_codebook(
        input,
        gate,
        Some((up, up_format)),
        ids,
        map,
        output,
        format,
        rows,
        cols,
        experts,
        selected,
        false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_swiglu(
    input: CubeTensor,
    gate: CubeTensor,
    up: CubeTensor,
    ids: CubeTensor,
    gate_format: u32,
    up_format: u32,
    rows: usize,
    cols: usize,
    experts: usize,
    shape: Shape,
) -> CubeTensor {
    let tokens = ids.meta.shape()[0];
    assert!(tokens > 0);
    assert!(supports_swiglu(gate_format) && supports_swiglu(up_format));
    assert!(rows > 0 && rows <= 4 * 65535);
    assert!(cols > 0 && cols % 256 == 0);
    let routes = ids.meta.num_elements();
    assert!((1..=65535).contains(&routes));
    let bytes = shape.num_elements() * 4;
    let output = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape,
        input.client.empty(bytes),
        DType::F32,
    );
    if tokens > 1 {
        launch_batched_swiglu(
            &input,
            &gate,
            &up,
            ids,
            &output,
            gate_format,
            up_format,
            rows,
            cols,
            experts,
        );
        return output;
    }
    if factored_enabled() {
        launch_codebook(
            &input,
            &gate,
            Some((&up, up_format)),
            ids,
            None,
            &output,
            gate_format,
            rows,
            cols,
            experts,
            routes,
            false,
        );
        return output;
    }
    // Both inputs' independently validated GGUF layouts consist of whole
    // u16 words. Spatial grid tails and route IDs are checked in the kernel.
    unsafe {
        project_swiglu::launch_unchecked(
            &input.client,
            CubeCount::Static(rows.div_ceil(4) as u32, routes as u32, 1),
            CubeDim::new_1d(128),
            input.clone().into_tensor_arg(),
            packed_words(&gate).into_tensor_arg(),
            packed_words(&up).into_tensor_arg(),
            portable::tables(&input).into_tensor_arg(),
            ids.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            gate_format,
            up_format,
            rows,
            cols,
            experts,
        );
    }
    output
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch(
    input: CubeTensor,
    packed: CubeTensor,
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
    let output = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape,
        input.client.empty(count * 4),
        DType::F32,
    );
    if format == 29 {
        if let Some(mode) = iq1m_popcount::activation_mode(&input) {
            iq1m_popcount::launch(
                &input, &packed, ids, &output, rows, cols, experts, selected, expanded, mode,
            );
            return output;
        }
    }
    let routes = ids.meta.num_elements();
    // Bound both the route index scan and its workspace. Larger prompts still
    // get the octet kernel, just without sharing weights among routes.
    let grouped =
        routes >= 2 * selected && routes <= MAX_MATRIX_ROUTES && experts <= MAX_GROUPED_EXPERTS;
    if !grouped && factored_enabled() {
        launch_codebook(
            &input, &packed, None, ids, None, &output, format, rows, cols, experts, selected,
            expanded,
        );
        return output;
    }
    let half = super::fp16_operands() && super::supports_matrix(&input, cubecl::ir::FloatKind::F16);
    let matrix = grouped
        && matrix_enabled()
        && (half || super::supports_matrix(&input, cubecl::ir::FloatKind::F32));
    let wide_sparse = matrix
        && !half
        && (format == 23 || (format == 18 && routes >= experts && routed_wide::iq3_enabled()));
    let matrix_min_routes = if wide_sparse { 2 } else { 4 };
    let map = if grouped {
        let words = experts * (routes + 1);
        CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            Shape::new([words]),
            input.client.empty(words * 4),
            DType::U32,
        )
    } else {
        CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            Shape::new([1]),
            input.client.empty(4),
            DType::U32,
        )
    };
    let weights = packed_words(&packed);
    let work = if grouped { experts } else { routes };
    let gy = work.min(65535);
    // Shapes, contiguous inputs, and packed byte length were checked by
    // launch_routed. Hosts fall back before the grid limits are exceeded.
    unsafe {
        if grouped {
            map_routes::launch_unchecked(
                &input.client,
                CubeCount::Static(experts.div_ceil(128) as u32, 1, 1),
                CubeDim::new_1d(128),
                ids.clone().into_tensor_arg(),
                map.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                experts,
                rows,
            );
        }
        if matrix {
            let iq1m_half_decode = half && format == 29 && iq1m_half_decode_enabled();
            let factored = half && format == 29 && iq1m_factored_matrix_enabled();
            let (threads, route_tiles, private_results) = if half && format == 29 && !factored {
                iq1m_matrix_tile()
            } else {
                (128, 1, false)
            };
            let grid = CubeCount::Static(rows.div_ceil(threads / 4) as u32, experts as u32, 1);
            macro_rules! launch {
                ($ty:ty, $short_only:expr) => {
                    project_matrix::launch_unchecked::<$ty>(
                        &input.client,
                        grid,
                        CubeDim::new_1d(threads as u32),
                        input.clone().into_tensor_arg(),
                        weights.clone().into_tensor_arg(),
                        portable::tables(&input).into_tensor_arg(),
                        map.clone().into_tensor_arg(),
                        output.clone().into_tensor_arg(),
                        format,
                        rows,
                        cols,
                        selected,
                        (routes + 1) as u32,
                        expanded,
                        iq1m_half_decode,
                        threads,
                        route_tiles,
                        private_results,
                        $short_only,
                    )
                };
            }
            let wide_iq1m = !half && format == 29 && routed_wide::iq1m_enabled();
            if wide_iq1m || wide_sparse {
                routed_wide::project::launch_unchecked(
                    &input.client,
                    CubeCount::Static(rows.div_ceil(64) as u32, experts as u32, 1),
                    CubeDim::new_1d(128),
                    input.clone().into_tensor_arg(),
                    weights.clone().into_tensor_arg(),
                    portable::tables(&input).into_tensor_arg(),
                    map.clone().into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    rows,
                    cols,
                    selected,
                    (routes + 1) as u32,
                    expanded,
                    format,
                    if wide_iq1m { 9 } else { matrix_min_routes },
                );
                // Each matrix kernel handles a disjoint range of route
                // counts, so sparse experts keep their smaller tile.
                if wide_iq1m {
                    launch!(f32, true);
                }
            } else if factored {
                project_matrix_iq1m_factored::launch_unchecked(
                    &input.client,
                    grid,
                    CubeDim::new_1d(128),
                    input.clone().into_tensor_arg(),
                    weights.clone().into_tensor_arg(),
                    portable::tables(&input).into_tensor_arg(),
                    map.clone().into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    rows,
                    cols,
                    selected,
                    (routes + 1) as u32,
                    expanded,
                );
            } else if half {
                launch!(f16, false);
            } else {
                launch!(f32, false);
            }
        }
        project::launch_unchecked(
            &input.client,
            CubeCount::Static(rows.div_ceil(4) as u32, gy as u32, work.div_ceil(gy) as u32),
            CubeDim::new_1d(128),
            input.clone().into_tensor_arg(),
            weights.into_tensor_arg(),
            portable::tables(&input).into_tensor_arg(),
            ids.into_tensor_arg(),
            map.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            format,
            rows,
            cols,
            experts,
            selected,
            expanded,
            grouped,
            matrix,
            matrix_min_routes,
            if grouped { 4 } else { 1 },
        );
    }
    output
}
