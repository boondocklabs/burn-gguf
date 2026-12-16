//! Packed GGUF kernels compiled by CubeCL to native MSL. Keeping an expanded
//! kernel gives WGPU the explicit buffer layout required by Metal passthrough.
use super::{CubeDevice, CubeTensor, DType, Shape, into_contiguous};
use cubecl::prelude::*;
use half::f16;
mod decode_iq4;
mod decode_q4;
mod decode_q6;
mod q8_gemm;
pub(super) mod routed_iq;
use super::portable;
pub(super) fn fp16_operands() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BURN_GGUF_METAL_FP16_OPERANDS").is_ok_and(|v| v == "1"))
}

fn supports_matrix(input: &CubeTensor, kind: cubecl::ir::FloatKind) -> bool {
    input
        .client
        .properties()
        .features
        .matmul
        .cmma
        .contains(&cubecl::ir::features::MmaConfig {
            a_type: kind.into(),
            b_type: kind.into(),
            cd_type: cubecl::ir::FloatKind::F32.into(),
            m: 8,
            n: 8,
            k: 8,
        })
}

#[cube(launch_unchecked)]
fn expand_weights<F: Float>(
    raw: &Tensor<u8>,
    out: &mut Tensor<F>,
    #[comptime] format: u32,
    #[comptime] offset: usize,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let i = group * 256 + UNIT_POS_X as usize;
    if i < out.len() {
        out[i] = F::cast_from(weight(raw, offset + i, format));
    }
}
// Expand four consecutive pairs with one scale load. Q8_0 blocks have
// 16-bit alignment, including when they are viewed directly from the GGUF.
#[cube(launch_unchecked)]
fn expand_q8<F: Float>(
    words: &Tensor<u16>,
    out: &mut Tensor<Vector<F, Const<4>>>,
    #[comptime] block_offset: usize,
    #[comptime] packets: usize,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let packet = group * 128 + UNIT_POS_X as usize;
    if packet >= packets {
        terminate!();
    }
    let offset = (block_offset + packet / 4) * 17;
    let scale = f32::cast_from(f16::reinterpret(words[offset]));
    #[unroll]
    for i in 0usize..2 {
        let mut values = Vector::<F, Const<4>>::empty();
        #[unroll]
        for j in 0usize..2 {
            let pair = u32::cast_from(words[offset + 1 + packet % 4 * 4 + i * 2 + j]);
            let lo = (i32::cast_from(pair & 255) ^ 128) - 128;
            let hi = (i32::cast_from(pair >> 8) ^ 128) - 128;
            values.insert(j * 2, F::cast_from(scale * f32::cast_from(lo)));
            values.insert(j * 2 + 1, F::cast_from(scale * f32::cast_from(hi)));
        }
        out[packet * 2 + i] = values;
    }
}

#[cube]
fn stage_qk<F: Float>(
    raw: &Tensor<u16>,
    tile: &mut Shared<[F]>,
    lane: usize,
    block: usize,
    row0: usize,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] expert: usize,
    #[comptime] q5: bool,
) {
    let row = row0 + lane / 4;
    if row >= rows {
        #[unroll]
        for j in 0usize..8 {
            tile[lane * 8 + j] = F::cast_from(0.0f32);
        }
    } else {
        let p = ((expert * rows + row) * (cols / 256) + block / 8)
            * comptime!(if q5 { 88usize } else { 72usize });
        let sub = block % 8;
        let shift = u32::cast_from(8 * (sub % 2));
        let scale_byte = u32::cast_from(raw[p + 2 + (sub % 4) / 2]) >> shift;
        let min_byte = u32::cast_from(raw[p + 4 + (sub % 4) / 2]) >> shift;
        let mut sc = scale_byte & 63;
        let mut mn = min_byte & 63;
        if sub >= 4 {
            let extra = u32::cast_from(raw[p + 6 + (sub % 4) / 2]) >> shift;
            sc = (extra & 15) | ((scale_byte & 192) >> 2);
            mn = ((extra >> 4) & 15) | ((min_byte & 192) >> 2);
        }
        let scale = f32::cast_from(f16::reinterpret(raw[p])) * f32::cast_from(sc);
        let minimum = f32::cast_from(f16::reinterpret(raw[p + 1])) * f32::cast_from(mn);
        let q = p + comptime!(if q5 { 24usize } else { 8usize }) + (sub / 2) * 16 + lane % 4 * 4;
        #[unroll]
        for j in 0usize..4 {
            let w = u32::cast_from(raw[q + j]) >> u32::cast_from(4 * (sub % 2));
            let mut high = 0u32;
            if comptime!(q5) {
                high =
                    (u32::cast_from(raw[p + 8 + lane % 4 * 4 + j]) >> u32::cast_from(sub)) & 0x0101;
            }
            tile[lane * 8 + 2 * j] =
                F::cast_from(scale * f32::cast_from((w & 15) | ((high & 1) << 4)) - minimum);
            tile[lane * 8 + 2 * j + 1] = F::cast_from(
                scale * f32::cast_from(((w >> 8) & 15) | ((high >> 8) << 4)) - minimum,
            );
        }
    }
}

// Q8_0 stores one FP16 scale followed by 32 signed bytes per block.
#[cube]
fn stage_q8<F: Float>(
    raw: &Tensor<u16>,
    tile: &mut Shared<[F]>,
    packet: usize,
    block: usize,
    row0: usize,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] expert: usize,
) {
    let row = row0 + packet / 4;
    if row < rows {
        let offset = ((expert * rows + row) * (cols / 32) + block) * 17;
        let scale = f32::cast_from(f16::reinterpret(raw[offset]));
        #[unroll]
        for j in 0usize..4 {
            let pair = u32::cast_from(raw[offset + 1 + packet % 4 * 4 + j]);
            let lo = i32::cast_from(pair & 255) ^ 128;
            let hi = i32::cast_from(pair >> 8) ^ 128;
            tile[packet * 8 + j * 2] = F::cast_from(scale * f32::cast_from(lo - 128));
            tile[packet * 8 + j * 2 + 1] = F::cast_from(scale * f32::cast_from(hi - 128));
        }
    } else {
        #[unroll]
        for j in 0usize..8 {
            tile[packet * 8 + j] = F::cast_from(0.0f32);
        }
    }
}

// Share each packed Q8_0 block across up to four prompt tokens.
#[cube(launch_unchecked)]
fn matmul_q8_short(
    input: &Tensor<f32>,
    words: &Tensor<u16>,
    out: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] expert: usize,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let item = group * 4 + UNIT_POS_X as usize / 32;
    let tokens = input.shape(0);
    let token = item / rows * 4;
    if token >= tokens {
        terminate!();
    }
    let row = item % rows;
    let lane = UNIT_POS_X as usize % 32;
    let mut sums = Array::<f32>::new(4usize);
    #[unroll]
    for t in 0usize..4 {
        sums[t] = 0.0f32;
    }
    let blocks = cols / 32;
    let start = (expert * rows + row) * blocks;
    // Keep the bounds predicates uniform across each SIMD group.
    for b in 0..blocks {
        let offset = (start + b) * 17;
        let scale = f32::cast_from(f16::reinterpret(words[offset]));
        let pair = u32::cast_from(words[offset + 1 + lane / 2]);
        let byte = (pair >> u32::cast_from((lane % 2) * 8)) & 255;
        let w = scale * f32::cast_from((i32::cast_from(byte) ^ 128) - 128);
        let k = b * 32 + lane;
        #[unroll]
        for t in 0usize..4 {
            if token + t < tokens {
                sums[t] += input[(token + t) * cols + k] * w;
            }
        }
    }
    #[unroll]
    for t in 0usize..4 {
        let sum = plane_sum(sums[t]);
        if lane == 0 && token + t < tokens {
            out[(token + t) * rows + row] = sum;
        }
    }
}

#[cube(launch_unchecked)]
fn matmul_matrix<F: Float>(
    input: &Tensor<f32>,
    raw: &Tensor<u8>,
    words: &Tensor<u16>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] expert: usize,
    #[comptime] direct: bool,
    #[comptime] token_rows: usize,
    #[comptime] packed_k: bool,
    #[comptime] wide: bool,
) {
    let tile_rows = comptime!(if wide { 64usize } else { 32usize });
    let weight_tile_size = comptime!(tile_rows * 32);
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let m = input.shape(0);
    let token_tiles = (m + token_rows - 1) / token_rows;
    let token0 = (group % token_tiles) * token_rows;
    let row0 = (group / token_tiles) * tile_rows;
    if row0 >= rows {
        terminate!();
    }
    let lane = UNIT_POS_X as usize;
    let plane = lane / 32;
    let ao = (plane / 2) * 512;
    let bo = (plane % 2) * 512;
    let mut a = Shared::<[F]>::new_slice(token_rows * 32);
    let mut b = Shared::<[F]>::new_slice(weight_tile_size);
    let c00 = routed_iq::routed_matrix_accumulator();
    let c01 = routed_iq::routed_matrix_accumulator();
    let c10 = routed_iq::routed_matrix_accumulator();
    let c11 = routed_iq::routed_matrix_accumulator();
    let c02 = routed_iq::routed_matrix_accumulator();
    let c03 = routed_iq::routed_matrix_accumulator();
    let c12 = routed_iq::routed_matrix_accumulator();
    let c13 = routed_iq::routed_matrix_accumulator();
    for block in 0..(cols + 31) / 32 {
        let mut i = lane;
        while i < token_rows * 32 {
            let k = block * 32 + i % 32;
            let r = i / 32;
            a[i] = F::cast_from(if token0 + r < m && k < cols {
                input[(token0 + r) * cols + k]
            } else {
                0.0f32
            });
            i += token_rows * 4;
        }
        if comptime!(packed_k) {
            if lane < 128 {
                stage_qk::<F>(
                    words,
                    &mut b,
                    lane,
                    block,
                    row0,
                    rows,
                    cols,
                    expert,
                    comptime!(format == 13),
                );
                if comptime!(wide) {
                    stage_qk::<F>(
                        words,
                        &mut b,
                        lane + 128,
                        block,
                        row0,
                        rows,
                        cols,
                        expert,
                        true,
                    );
                }
            }
        } else if comptime!(format == 8) {
            let mut packet = lane;
            while packet < 128 {
                stage_q8::<F>(words, &mut b, packet, block, row0, rows, cols, expert);
                packet += token_rows * 4;
            }
        } else {
            let mut i = lane;
            while i < 1024 {
                let k = block * 32 + i % 32;
                let r = i / 32;
                b[i] = F::cast_from(if row0 + r < rows && k < cols {
                    weight(raw, (expert * rows + row0 + r) * cols + k, format)
                } else {
                    0.0f32
                });
                i += token_rows * 4;
            }
        }
        sync_cube();
        #[unroll]
        for k in 0usize..4 {
            let k = k * 8;
            let a0 = cmma::Matrix::<F>::from_slice(
                cmma::MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                cmma::MatrixLayout::RowMajor,
                &a[ao + k..token_rows * 32],
                32,
            );
            let a1 = cmma::Matrix::<F>::from_slice(
                cmma::MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                cmma::MatrixLayout::RowMajor,
                &a[ao + 256 + k..token_rows * 32],
                32,
            );
            let b0 = cmma::Matrix::<F>::from_slice(
                cmma::MatrixIdent::B,
                8usize,
                8usize,
                8usize,
                cmma::MatrixLayout::ColMajor,
                &b[bo + k..weight_tile_size],
                32,
            );
            let b1 = cmma::Matrix::<F>::from_slice(
                cmma::MatrixIdent::B,
                8usize,
                8usize,
                8usize,
                cmma::MatrixLayout::ColMajor,
                &b[bo + 256 + k..weight_tile_size],
                32,
            );
            cmma::execute(&a0, &b0, &c00, &c00);
            cmma::execute(&a0, &b1, &c01, &c01);
            cmma::execute(&a1, &b0, &c10, &c10);
            cmma::execute(&a1, &b1, &c11, &c11);
            if comptime!(wide) {
                let b2 = cmma::Matrix::<F>::from_slice(
                    cmma::MatrixIdent::B,
                    8usize,
                    8usize,
                    8usize,
                    cmma::MatrixLayout::ColMajor,
                    &b[bo + 1024 + k..weight_tile_size],
                    32,
                );
                let b3 = cmma::Matrix::<F>::from_slice(
                    cmma::MatrixIdent::B,
                    8usize,
                    8usize,
                    8usize,
                    cmma::MatrixLayout::ColMajor,
                    &b[bo + 1280 + k..weight_tile_size],
                    32,
                );
                cmma::execute(&a0, &b2, &c02, &c02);
                cmma::execute(&a0, &b3, &c03, &c03);
                cmma::execute(&a1, &b2, &c12, &c12);
                cmma::execute(&a1, &b3, &c13, &c13);
            }
        }
        sync_cube();
    }
    if comptime!(direct) {
        let length = out.len();
        let co = (token0 + (plane / 2) * 16) * rows + row0 + (plane % 2) * 16;
        cmma::store(
            &mut out[co..length],
            &c00,
            rows as u32,
            cmma::MatrixLayout::RowMajor,
        );
        cmma::store(
            &mut out[co + 8..length],
            &c01,
            rows as u32,
            cmma::MatrixLayout::RowMajor,
        );
        cmma::store(
            &mut out[co + 8 * rows..length],
            &c10,
            rows as u32,
            cmma::MatrixLayout::RowMajor,
        );
        cmma::store(
            &mut out[co + 8 * rows + 8..length],
            &c11,
            rows as u32,
            cmma::MatrixLayout::RowMajor,
        );
        if comptime!(wide) {
            cmma::store(
                &mut out[co + 32..length],
                &c02,
                rows as u32,
                cmma::MatrixLayout::RowMajor,
            );
            cmma::store(
                &mut out[co + 40..length],
                &c03,
                rows as u32,
                cmma::MatrixLayout::RowMajor,
            );
            cmma::store(
                &mut out[co + 8 * rows + 32..length],
                &c12,
                rows as u32,
                cmma::MatrixLayout::RowMajor,
            );
            cmma::store(
                &mut out[co + 8 * rows + 40..length],
                &c13,
                rows as u32,
                cmma::MatrixLayout::RowMajor,
            );
        }
    } else {
        let co = (plane / 2) * 512 + (plane % 2) * 16;
        let mut result = Shared::<[f32]>::new_slice(1024usize);
        cmma::store(
            &mut result[co..1024],
            &c00,
            32,
            cmma::MatrixLayout::RowMajor,
        );
        cmma::store(
            &mut result[co + 8..1024],
            &c01,
            32,
            cmma::MatrixLayout::RowMajor,
        );
        cmma::store(
            &mut result[co + 256..1024],
            &c10,
            32,
            cmma::MatrixLayout::RowMajor,
        );
        cmma::store(
            &mut result[co + 264..1024],
            &c11,
            32,
            cmma::MatrixLayout::RowMajor,
        );
        sync_cube();
        let mut i = lane;
        while i < 1024 {
            let token = token0 + i / 32;
            let row = row0 + i % 32;
            if token < m && row < rows {
                out[token * rows + row] = result[i];
            }
            i += 128;
        }
    }
}
#[cube]
fn read16(raw: &Tensor<u8>, p: usize) -> u32 {
    u32::cast_from(raw[p]) | (u32::cast_from(raw[p + 1]) << 8)
}
#[cube]
fn hf(raw: &Tensor<u8>, p: usize) -> f32 {
    f32::cast_from(f16::reinterpret(u16::cast_from(read16(raw, p))))
}
use portable::{basic_weight as weight, iq4_value};

#[cube(launch_unchecked)]
fn matmul_packets(
    input: &Tensor<f32>,
    raw: &Tensor<u8>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] expert: usize,
    #[comptime] tile: usize,
) {
    // Each SIMD group covers one output channel and a 256-weight block at a
    // time. A lane decodes eight values sharing scales; prefill reuses those
    // values across four tokens before reducing one accumulator per token.
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let work = group * 4 + UNIT_POS_X as usize / 32;
    let m = out.len() / rows;
    let row = work % rows;
    let token0 = (work / rows) * tile;
    if token0 >= m {
        terminate!();
    }
    let lane = UNIT_POS_X as usize % 32;
    let g = lane / 4;
    let j0 = (lane % 4) * 8;
    let bytes = comptime!(if format == 12 {
        144
    } else if format == 13 {
        176
    } else if format == 14 {
        210
    } else {
        136
    });
    let mut sums = Array::<f32>::new(tile);
    for block in 0..cols / 256 {
        let p = ((expert * rows + row) * (cols / 256) + block) * bytes;
        let mut scale = 0.0f32;
        let mut minimum = 0.0f32;
        if comptime!(format == 12 || format == 13) {
            let sc = if g < 4 {
                u32::cast_from(raw[p + 4 + g]) & 63
            } else {
                (u32::cast_from(raw[p + 8 + g]) & 15) | ((u32::cast_from(raw[p + g]) >> 6) << 4)
            };
            let mn = if g < 4 {
                u32::cast_from(raw[p + 8 + g]) & 63
            } else {
                (u32::cast_from(raw[p + 8 + g]) >> 4) | ((u32::cast_from(raw[p + 4 + g]) >> 6) << 4)
            };
            scale = hf(raw, p) * f32::cast_from(sc);
            minimum = hf(raw, p + 2) * f32::cast_from(mn);
        }
        if comptime!(format == 14) {
            scale = hf(raw, p + 208)
                * f32::cast_from(i8::reinterpret(
                    raw[p + 192 + (g / 4) * 8 + (g % 4) * 2 + j0 / 16],
                ));
        }
        if comptime!(format == 23) {
            let sc = ((u32::cast_from(raw[p + 4 + g / 2]) >> u32::cast_from(4 * (g % 2))) & 15)
                | (((read16(raw, p + 2) >> u32::cast_from(2 * g)) & 3) << 4);
            scale = hf(raw, p) * f32::cast_from(i32::cast_from(sc) - 32);
        }
        #[unroll]
        for j in 0..8 {
            let j = j0 + j;
            let mut value = 0.0f32;
            if comptime!(format == 12 || format == 13) {
                let off = comptime!(if format == 12 { 16 } else { 48 });
                let mut code = (u32::cast_from(raw[p + off + (g / 2) * 32 + j])
                    >> u32::cast_from(4 * (g % 2)))
                    & 15;
                if comptime!(format == 13) {
                    code |= ((u32::cast_from(raw[p + 16 + j]) >> u32::cast_from(g)) & 1) << 4;
                }
                value = scale * f32::cast_from(code) - minimum;
            }
            if comptime!(format == 14) {
                let lo = (u32::cast_from(raw[p + (g / 4) * 64 + (g % 2) * 32 + j])
                    >> u32::cast_from(4 * ((g % 4) / 2)))
                    & 15;
                let hi = (u32::cast_from(raw[p + 128 + (g / 4) * 32 + j])
                    >> u32::cast_from(2 * (g % 4)))
                    & 3;
                value = scale * f32::cast_from(i32::cast_from(lo | (hi << 4)) - 32);
            }
            if comptime!(format == 23) {
                let code = (u32::cast_from(raw[p + 8 + g * 16 + j % 16])
                    >> u32::cast_from(4 * (j / 16)))
                    & 15;
                value = scale * iq4_value(code);
            }
            #[unroll]
            for r in 0..tile {
                if token0 + r < m {
                    sums[r] += input[(token0 + r) * cols + block * 256 + g * 32 + j] * value;
                }
            }
        }
    }
    #[unroll]
    for r in 0..tile {
        let sum = plane_sum(sums[r]);
        if lane == 0 && token0 + r < m {
            out[(token0 + r) * rows + row] = sum;
        }
    }
}
#[cube(launch_unchecked)]
fn matmul_decode(
    input: &Tensor<f32>,
    raw: &Tensor<u8>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] expert: usize,
    #[comptime] factored: bool,
    #[comptime] row_tile: usize,
    #[comptime] blocks_per_simd: usize,
) {
    // By default, each SIMD computes two output rows and reuses their input
    // packet. Lanes own multiple K blocks without shared-memory reduction.
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let row0 = (group * 4 + UNIT_POS_X as usize / 32) * row_tile;
    if row0 >= rows {
        terminate!();
    }
    let lane = UNIT_POS_X as usize % 32;
    let packet = comptime!(8 * blocks_per_simd);
    let lanes_per_block = comptime!(32 / blocks_per_simd);
    let lane_block = lane / lanes_per_block;
    let within = lane % lanes_per_block;
    let lanes_per_group = comptime!(32 / packet);
    let g = within / lanes_per_group;
    let j0 = (within % lanes_per_group) * packet;
    let bytes = comptime!(if format == 12 {
        144
    } else if format == 13 {
        176
    } else if format == 14 {
        210
    } else {
        136
    });
    let chains = comptime!(if factored { 1usize } else { 8usize });
    let mut sums = Array::<f32>::new(row_tile * chains);
    let mut block0 = 0usize;
    while block0 < cols / 256 {
        let block = block0 + lane_block;
        if block < cols / 256 {
            let mut activations = Array::<f32>::new(packet);
            let mut local_x = Array::<f32>::new(4usize);
            #[unroll]
            for v in 0..packet {
                let x = input[block * 256 + g * 32 + j0 + v];
                activations[v] = x;
                if comptime!(factored && (format == 12 || format == 13)) {
                    local_x[v % 4] += x;
                }
            }
            let mut x_sum = 0.0f32;
            if comptime!(factored && (format == 12 || format == 13)) {
                #[unroll]
                for v in 0..4 {
                    x_sum += local_x[v];
                }
            }
            #[unroll]
            for r in 0..row_tile {
                let row = row0 + r;
                if row < rows {
                    let p = ((expert * rows + row) * (cols / 256) + block) * bytes;
                    let mut scale = 0.0f32;
                    let mut minimum = 0.0f32;
                    if comptime!(format == 12 || format == 13) {
                        let sc = if g < 4 {
                            u32::cast_from(raw[p + 4 + g]) & 63
                        } else {
                            (u32::cast_from(raw[p + 8 + g]) & 15)
                                | ((u32::cast_from(raw[p + g]) >> 6) << 4)
                        };
                        let mn = if g < 4 {
                            u32::cast_from(raw[p + 8 + g]) & 63
                        } else {
                            (u32::cast_from(raw[p + 8 + g]) >> 4)
                                | ((u32::cast_from(raw[p + 4 + g]) >> 6) << 4)
                        };
                        scale = hf(raw, p) * f32::cast_from(sc);
                        minimum = hf(raw, p + 2) * f32::cast_from(mn);
                    }
                    if comptime!(format == 14) {
                        scale = hf(raw, p + 208)
                            * f32::cast_from(i8::reinterpret(
                                raw[p + 192 + (g / 4) * 8 + (g % 4) * 2 + j0 / 16],
                            ));
                    }
                    if comptime!(format == 23) {
                        let sc = ((u32::cast_from(raw[p + 4 + g / 2])
                            >> u32::cast_from(4 * (g % 2)))
                            & 15)
                            | (((read16(raw, p + 2) >> u32::cast_from(2 * g)) & 3) << 4);
                        scale = hf(raw, p) * f32::cast_from(i32::cast_from(sc) - 32);
                    }
                    let mut local_dot = Array::<f32>::new(4usize);
                    #[unroll]
                    for v in 0..packet {
                        let j = j0 + v;
                        let mut value = 0.0f32;
                        if comptime!(format == 12 || format == 13) {
                            let off = comptime!(if format == 12 { 16 } else { 48 });
                            let mut code = (u32::cast_from(raw[p + off + (g / 2) * 32 + j])
                                >> u32::cast_from(4 * (g % 2)))
                                & 15;
                            if comptime!(format == 13) {
                                code |= ((u32::cast_from(raw[p + 16 + j]) >> u32::cast_from(g))
                                    & 1)
                                    << 4;
                            }
                            value = if comptime!(factored) {
                                f32::cast_from(code)
                            } else {
                                scale * f32::cast_from(code) - minimum
                            };
                        }
                        if comptime!(format == 14) {
                            let lo = (u32::cast_from(raw[p + (g / 4) * 64 + (g % 2) * 32 + j])
                                >> u32::cast_from(4 * ((g % 4) / 2)))
                                & 15;
                            let hi = (u32::cast_from(raw[p + 128 + (g / 4) * 32 + j])
                                >> u32::cast_from(2 * (g % 4)))
                                & 3;
                            let code = f32::cast_from(i32::cast_from(lo | (hi << 4)) - 32);
                            value = if comptime!(factored) {
                                code
                            } else {
                                scale * code
                            };
                        }
                        if comptime!(format == 23) {
                            let code = (u32::cast_from(raw[p + 8 + g * 16 + j % 16])
                                >> u32::cast_from(4 * (j / 16)))
                                & 15;
                            value = if comptime!(factored) {
                                iq4_value(code)
                            } else {
                                scale * iq4_value(code)
                            };
                        }
                        let x = activations[v];
                        if comptime!(factored) {
                            local_dot[v % 4] += x * value;
                        } else {
                            sums[r * chains + v % 8] += x * value;
                        }
                    }
                    if comptime!(factored) {
                        let mut dot = 0.0f32;
                        #[unroll]
                        for j in 0..4 {
                            dot += local_dot[j];
                        }
                        if comptime!(format == 12 || format == 13) {
                            sums[r] += scale * dot - minimum * x_sum;
                        } else {
                            sums[r] += scale * dot;
                        }
                    }
                }
            }
        }
        block0 += blocks_per_simd;
    }
    #[unroll]
    for r in 0..row_tile {
        let mut total = 0.0f32;
        #[unroll]
        for j in 0..chains {
            total += sums[r * chains + j];
        }
        let sum = plane_sum(total);
        if lane == 0 && row0 + r < rows {
            out[row0 + r] = sum;
        }
    }
}
/// Dense F32 weights in GGUF are already a native GPU matrix. Do not
/// reconstruct those values from four byte loads per multiply.
#[cube(launch_unchecked)]
fn matmul_f32(
    input: &Tensor<f32>,
    weights: &Tensor<f32>,
    out: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] expert: usize,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let idx = group * 4 + UNIT_POS_X as usize / 32;
    let lane = UNIT_POS_X as usize % 32;
    if idx >= out.len() {
        terminate!();
    }
    let row = idx % rows;
    let token = idx / rows;
    let w = (expert * rows + row) * cols;
    let x = token * cols;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut k = lane;
    while k + 96 < cols {
        s0 += input[x + k] * weights[w + k];
        s1 += input[x + k + 32] * weights[w + k + 32];
        s2 += input[x + k + 64] * weights[w + k + 64];
        s3 += input[x + k + 96] * weights[w + k + 96];
        k += 128;
    }
    while k < cols {
        s0 += input[x + k] * weights[w + k];
        k += 32;
    }
    let sum = plane_sum((s0 + s1) + (s2 + s3));
    if lane == 0 {
        out[idx] = sum;
    }
}

#[cube(launch_unchecked)]
fn matmul(
    input: &Tensor<f32>,
    raw: &Tensor<u8>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
    #[comptime] expert: usize,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let idx = group * 4 + UNIT_POS_X as usize / 32;
    let lane = UNIT_POS_X as usize % 32;
    if idx >= out.len() {
        terminate!();
    }
    let row = idx % rows;
    let token = idx / rows;
    let mut sum = 0.0f32;
    let mut k = lane;
    while k < cols {
        sum += input[token * cols + k] * weight(raw, (expert * rows + row) * cols + k, format);
        k += 32;
    }
    let sum = plane_sum(sum);
    if lane == 0 {
        out[idx] = sum;
    }
}
#[cube(launch_unchecked)]
fn embedding(
    ids: &Tensor<i32>,
    raw: &Tensor<u8>,
    out: &mut Tensor<f32>,
    #[comptime] format: u32,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let group = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    let idx = group * 128 + UNIT_POS_X as usize;
    if idx >= out.len() {
        terminate!();
    }
    let token = ids[idx / cols];
    if token >= 0 && token < i32::cast_from(rows) {
        out[idx] = weight(raw, usize::cast_from(token) * cols + idx % cols, format);
    } else {
        out[idx] = 0.;
    }
}
pub(super) fn launch(
    input: CubeTensor,
    packed: CubeTensor,
    format: u32,
    rows: usize,
    columns: usize,
    expert: usize,
    shape: Shape,
    embed: bool,
) -> CubeTensor {
    let count = shape.num_elements();
    if portable::compatibility(format) {
        return portable::launch(input, packed, format, rows, columns, expert, shape, embed);
    }
    static MATRIX_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *MATRIX_ENABLED
        .get_or_init(|| std::env::var("BURN_GGUF_METAL_MMA").map_or(true, |v| v != "0"));
    static F32_VIEW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let f32_view = *F32_VIEW
        .get_or_init(|| std::env::var("BURN_GGUF_METAL_F32_VIEW").map_or(true, |v| v != "0"));
    if f32_view && !embed && format == 0 && count != 0 {
        let len = packed.meta.num_elements() / 4;
        let tokens = count / rows;
        let use_gemm = tokens >= 8 && expert == 0 && len == rows * columns;
        let w = CubeTensor::new_contiguous(
            packed.client.clone(),
            packed.device.clone(),
            if use_gemm {
                Shape::new([rows, columns])
            } else {
                Shape::new([len])
            },
            packed.handle.clone(),
            DType::F32,
        );
        if use_gemm {
            return burn_cubecl::kernel::matmul::matmul(
                input,
                burn_cubecl::ops::permute(w, &[1, 0]),
                None,
                burn_cubecl::kernel::matmul::MatmulStrategy::default(),
                DType::F32,
            )
            .expect("Metal F32 GGUF GEMM");
        }
        let out = CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            shape,
            input.client.empty(count * 4),
            DType::F32,
        );
        let groups = count.div_ceil(4);
        let gx = groups.min(65535);
        unsafe {
            matmul_f32::launch_unchecked(
                &input.client,
                CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1),
                CubeDim::new_1d(128),
                input.clone().into_tensor_arg(),
                w.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                rows,
                columns,
                expert,
            );
        }
        return out;
    }
    // Word views alias the original packed bytes. Explicit layout overrides
    // and non-factored diagnostics continue through the general decode path.
    if !embed
        && enabled
        && count == rows
        && matches!(format, 12 | 13 | 14 | 23)
        && std::env::var("BURN_GGUF_METAL_DECODE").map_or(true, |v| v != "0")
        && std::env::var("BURN_GGUF_METAL_DECODE_FACTORED").map_or(true, |v| v != "0")
        && std::env::var_os("BURN_GGUF_METAL_DECODE_ROWS").is_none()
        && std::env::var_os("BURN_GGUF_METAL_DECODE_BLOCKS").is_none()
    {
        let enabled = |name| std::env::var(name).map_or(true, |v| v != "0");
        match format {
            12 if enabled("BURN_GGUF_METAL_Q4_WORDS") => {
                return decode_q4::launch(input, packed, rows, columns, expert, shape, false);
            }
            13 if enabled("BURN_GGUF_METAL_Q5_WORDS") => {
                return decode_q4::launch(input, packed, rows, columns, expert, shape, true);
            }
            14 if enabled("BURN_GGUF_METAL_Q6_WORDS") => {
                return decode_q6::launch(input, packed, rows, columns, expert, shape);
            }
            23 if enabled("BURN_GGUF_METAL_IQ4_WORDS") => {
                return decode_iq4::launch(input, packed, rows, columns, expert, shape);
            }
            _ => {}
        }
    }
    if !embed
        && enabled
        && format == 8
        && let Some(output) = q8_gemm::try_launch(&input, &packed, rows, columns, expert, &shape)
    {
        return output;
    }
    let cmma_supported = supports_matrix(&input, cubecl::ir::FloatKind::F32);
    static PACKED_K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let packed_k = matches!(format, 12 | 13)
        && *PACKED_K.get_or_init(|| {
            std::env::var("BURN_GGUF_METAL_PACKED_K_PREFILL").map_or(true, |v| v != "0")
        });
    static WIDE_Q5: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let half_workspace = std::env::var("BURN_GGUF_METAL_HALF").as_deref() == Ok("1");
    // Large Q5_K projections can stage packed weights per tile instead
    // of expanding the whole matrix before a separate GEMM.
    let wide = packed_k
        && format == 13
        && (128..=256).contains(&(count / rows))
        && rows >= 2048
        && rows % 64 == 0
        && !half_workspace
        && *WIDE_Q5.get_or_init(|| std::env::var("BURN_GGUF_METAL_Q5_WIDE").as_deref() != Ok("0"));
    // For compact Q8_0 weights, the tuned dense GEMM pays back a transient
    // expansion at moderate prompt lengths. Short inputs use the packed SIMD path.
    let tokens = count / rows;
    let compact_q8 = format == 8 && rows <= 2048 && columns <= 2048;
    let expand = std::env::var("BURN_GGUF_METAL_EXPAND").map_or(
        (tokens >= 128 && !wide) || (compact_q8 && tokens >= 16),
        |v| v == "1",
    );
    if !embed
        && enabled
        && cmma_supported
        && count / rows >= 16
        && expand
        && rows
            .checked_mul(columns)
            .is_some_and(|n| n <= 64 * 1024 * 1024)
    {
        // A transient projection workspace, released after GEMM. The model's
        // resident representation remains packed GGUF throughout.
        let half = half_workspace;
        let dense = CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            Shape::new([rows, columns]),
            input
                .client
                .empty(rows * columns * if half { 2 } else { 4 }),
            if half { DType::F16 } else { DType::F32 },
        );
        if format == 8 && tokens >= 128 {
            let words = CubeTensor::new_contiguous(
                packed.client.clone(),
                packed.device.clone(),
                Shape::new([packed.meta.num_elements() / 2]),
                packed.handle.clone(),
                DType::U16,
            );
            let groups = (rows * columns).div_ceil(128 * 8);
            let gx = groups.min(65535);
            let grid = CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1);
            let dim = CubeDim::new_1d(128);
            let offset = expert * (rows * columns / 32);
            let packets = rows * columns / 8;
            // Each thread owns an eight-value packet within a full GGUF block.
            unsafe {
                if half {
                    expand_q8::launch_unchecked::<f16>(
                        &input.client,
                        grid,
                        dim,
                        words.into_tensor_arg(),
                        dense.clone().into_tensor_arg(),
                        offset,
                        packets,
                    );
                } else {
                    expand_q8::launch_unchecked::<f32>(
                        &input.client,
                        grid,
                        dim,
                        words.into_tensor_arg(),
                        dense.clone().into_tensor_arg(),
                        offset,
                        packets,
                    );
                }
            }
        } else {
            let groups = (rows * columns).div_ceil(256);
            let gx = groups.min(65535);
            unsafe {
                if half {
                    expand_weights::launch_unchecked::<f16>(
                        &input.client,
                        CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1),
                        CubeDim::new_1d(256),
                        packed.into_tensor_arg(),
                        dense.clone().into_tensor_arg(),
                        format,
                        expert * rows * columns,
                    );
                } else {
                    expand_weights::launch_unchecked::<f32>(
                        &input.client,
                        CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1),
                        CubeDim::new_1d(256),
                        packed.into_tensor_arg(),
                        dense.clone().into_tensor_arg(),
                        format,
                        expert * rows * columns,
                    );
                }
            }
        }
        let input = if half {
            burn_cubecl::kernel::cast(input, DType::F16)
        } else {
            input
        };
        return burn_cubecl::kernel::matmul::matmul(
            input,
            burn_cubecl::ops::permute(dense, &[1, 0]),
            None,
            burn_cubecl::kernel::matmul::MatmulStrategy::default(),
            DType::F32,
        )
        .expect("Metal dense workspace GEMM");
    }
    let matrix = !embed && tokens >= 16 && rows >= 16 && enabled && cmma_supported;
    let direct = matrix && rows % 32 == 0;
    let token_rows = if !wide && direct && tokens >= 64 {
        64
    } else {
        32
    };
    let physical_count = if direct {
        (count / rows).div_ceil(token_rows) * token_rows * rows
    } else {
        count
    };
    let output = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape,
        input.client.empty(physical_count * 4),
        DType::F32,
    );
    if !embed && enabled && format == 8 && (2..16).contains(&tokens) {
        let items = tokens.div_ceil(4) * rows;
        let groups = items.div_ceil(4);
        let gx = groups.min(65535);
        let words = CubeTensor::new_contiguous(
            packed.client.clone(),
            packed.device.clone(),
            Shape::new([packed.meta.num_elements() / 2]),
            packed.handle.clone(),
            DType::U16,
        );
        // A plane works on one output row for up to four tokens.
        unsafe {
            matmul_q8_short::launch_unchecked(
                &input.client,
                CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1),
                CubeDim::new_1d(128),
                input.clone().into_tensor_arg(),
                words.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows,
                columns,
                expert,
            );
        }
        return output;
    }
    if !embed
        && enabled
        && count == rows
        && format >= 12
        && std::env::var("BURN_GGUF_METAL_DECODE").map_or(true, |v| v != "0")
    {
        let factored = std::env::var("BURN_GGUF_METAL_DECODE_FACTORED").map_or(true, |s| s != "0");
        let row_tile = std::env::var("BURN_GGUF_METAL_DECODE_ROWS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|n| [1, 2].contains(n))
            .unwrap_or(2);
        // Q6_K scales cover 16 values; its packets must not span 32 values.
        let blocks_per_simd = std::env::var("BURN_GGUF_METAL_DECODE_BLOCKS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|n| [1, 2, 4].contains(n) && (format != 14 || *n <= 2))
            .unwrap_or(if matches!(format, 12 | 13) { 4 } else { 2 });
        let groups = rows.div_ceil(4 * row_tile);
        let gx = groups.min(65535);
        // Input is contiguous, K is a multiple of 256, and packet/row tails are
        // guarded in the kernel. Each SIMD is 32 lanes on the Metal backend.
        unsafe {
            matmul_decode::launch_unchecked(
                &input.client,
                CubeCount::Static(gx as u32, groups.div_ceil(gx) as u32, 1),
                CubeDim::new_1d(128),
                input.clone().into_tensor_arg(),
                packed.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                format,
                rows,
                columns,
                expert,
                factored,
                row_tile,
                blocks_per_simd,
            );
        }
        return output;
    }
    if count > 0 {
        if matrix {
            let kernel_output = CubeTensor::new_contiguous(
                output.client.clone(),
                output.device.clone(),
                Shape::new([physical_count / rows, rows]),
                output.handle.clone(),
                DType::F32,
            );
            let groups =
                (count / rows).div_ceil(token_rows) * rows.div_ceil(if wide { 64 } else { 32 });
            let grid_x = groups.min(65535);
            let words = CubeTensor::new_contiguous(
                packed.client.clone(),
                packed.device.clone(),
                Shape::new([packed.meta.num_elements() / 2]),
                packed.handle.clone(),
                DType::U16,
            );
            let half = fp16_operands()
                && matches!(format, 8 | 12 | 13 | 14 | 23)
                && supports_matrix(&input, cubecl::ir::FloatKind::F16);
            let grid = CubeCount::Static(grid_x as u32, groups.div_ceil(grid_x) as u32, 1);
            let block = CubeDim::new_1d((token_rows * 4) as u32);
            macro_rules! launch {
                ($ty:ty) => {
                    matmul_matrix::launch_unchecked::<$ty>(
                        &input.client,
                        grid,
                        block,
                        input.clone().into_tensor_arg(),
                        packed.into_tensor_arg(),
                        words.into_tensor_arg(),
                        kernel_output.into_tensor_arg(),
                        format,
                        rows,
                        columns,
                        expert,
                        direct,
                        token_rows,
                        packed_k,
                        wide,
                    )
                };
            }
            unsafe {
                if half {
                    launch!(f16);
                } else {
                    launch!(f32);
                }
            }
            return output;
        }
        // WGPU caps each dispatch dimension at 65535 groups. Large prefill
        // projections cross that limit even with short prompts.
        let tile = if !embed && format >= 12 && count / rows >= 4 {
            4
        } else {
            1
        };
        let work = if !embed && format >= 12 {
            (count / rows).div_ceil(tile) * rows
        } else {
            count
        };
        let groups = work.div_ceil(if embed { 128 } else { 4 });
        let grid_x = groups.min(65535);
        let grid = CubeCount::Static(grid_x as u32, groups.div_ceil(grid_x) as u32, 1);
        unsafe {
            if embed {
                embedding::launch_unchecked(
                    &input.client,
                    grid,
                    CubeDim::new_1d(128),
                    input.clone().into_tensor_arg(),
                    packed.into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    format,
                    rows,
                    columns,
                );
            } else if format >= 12 {
                matmul_packets::launch_unchecked(
                    &input.client,
                    grid,
                    CubeDim::new_1d(128),
                    input.clone().into_tensor_arg(),
                    packed.into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    format,
                    rows,
                    columns,
                    expert,
                    tile,
                );
            } else {
                matmul::launch_unchecked(
                    &input.client,
                    grid,
                    CubeDim::new_1d(128),
                    input.clone().into_tensor_arg(),
                    packed.into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    format,
                    rows,
                    columns,
                    expert,
                );
            }
        }
    }
    output
}
