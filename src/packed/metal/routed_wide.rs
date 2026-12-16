//! A 64-row by 32-route tile with a shared weight staging pass.
use super::{octet, routed_matrix_accumulator, value};
use cubecl::prelude::*;

pub(super) fn iq1m_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BURN_GGUF_METAL_IQ1M_WIDE").as_deref() != Ok("0"))
}

pub(super) fn iq3_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BURN_GGUF_METAL_IQ3_WIDE").as_deref() != Ok("0"))
}

#[cube(launch_unchecked)]
pub(super) fn project(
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
    #[comptime] format: u32,
    #[comptime] min_routes: usize,
) {
    let expert = CUBE_POS_Y as usize;
    let route_map = expert * usize::cast_from(stride);
    let count = usize::cast_from(map[route_map]);
    if count < min_routes {
        terminate!();
    }
    let row0 = CUBE_POS_X as usize * 64;
    let lane = UNIT_POS_X as usize;
    let plane = lane / 32;
    let plane_row = plane % 2 * 32;
    let plane_route = plane / 2 * 16;
    let local_row = lane / 2;
    let row = row0 + local_row;
    let local_route = lane / 4;
    let activation_chunk = lane % 4;
    // Pack 8x8 fragments contiguously, K fragment first. After the last
    // multiply, reuse this allocation for the FP32 result fragments.
    let mut tile = Shared::<[f32]>::new_slice(3072usize);
    let mut base = 0usize;
    while base < count {
        let c0 = routed_matrix_accumulator();
        let c1 = routed_matrix_accumulator();
        let c2 = routed_matrix_accumulator();
        let c3 = routed_matrix_accumulator();
        let c4 = routed_matrix_accumulator();
        let c5 = routed_matrix_accumulator();
        let c6 = routed_matrix_accumulator();
        let c7 = routed_matrix_accumulator();
        let first = base + plane_route < count && row0 + plane_row < rows;
        let second = base + plane_route + 8 < count;
        let route = base + local_route;
        let a_live = base + (local_route / 8) * 8 < count;
        let mut token_offset = 0usize;
        if route < count {
            let token = usize::cast_from(map[route_map + 1 + route]);
            token_offset = if comptime!(expanded) {
                token
            } else {
                token / selected
            } * cols;
        }
        for block in 0..cols / 32 {
            if a_live {
                let dest = (activation_chunk * 4 + local_route / 8) * 64 + local_route % 8 * 8;
                let src = token_offset + block * 32 + activation_chunk * 8;
                #[unroll]
                for j in 0usize..8 {
                    tile[dest + j] = if route < count {
                        input[src + j]
                    } else {
                        0.0f32
                    };
                }
            }
            #[unroll]
            for sub in 0usize..2 {
                let k_chunk = lane % 2 * 2 + sub;
                let dest = 1024 + (k_chunk * 8 + local_row / 8) * 64 + local_row % 8 * 8;
                if row < rows {
                    let weight_block = (expert * rows + row) * (cols / 256) + block / 8;
                    let q = octet(raw, tables, weight_block, (block % 8) * 4 + k_chunk, format);
                    #[unroll]
                    for j in 0usize..8 {
                        tile[dest + j] = value(q.lo, q.hi, q.signs, q.scale, q.delta, j, format);
                    }
                } else {
                    #[unroll]
                    for j in 0usize..8 {
                        tile[dest + j] = 0.0f32;
                    }
                }
            }
            sync_cube();
            if first {
                #[unroll]
                for k in 0usize..4 {
                    let w = 1024 + (k * 8 + plane_row / 8) * 64;
                    let b0 = cmma::Matrix::<f32>::from_slice(
                        cmma::MatrixIdent::B,
                        8usize,
                        8usize,
                        8usize,
                        cmma::MatrixLayout::ColMajor,
                        &tile[w..3072],
                        8,
                    );
                    let b1 = cmma::Matrix::<f32>::from_slice(
                        cmma::MatrixIdent::B,
                        8usize,
                        8usize,
                        8usize,
                        cmma::MatrixLayout::ColMajor,
                        &tile[w + 64..3072],
                        8,
                    );
                    let x = (k * 4 + plane_route / 8) * 64;
                    let a0 = cmma::Matrix::<f32>::from_slice(
                        cmma::MatrixIdent::A,
                        8usize,
                        8usize,
                        8usize,
                        cmma::MatrixLayout::RowMajor,
                        &tile[x..3072],
                        8,
                    );
                    cmma::execute(&a0, &b0, &c0, &c0);
                    cmma::execute(&a0, &b1, &c1, &c1);
                    let b2 = cmma::Matrix::<f32>::from_slice(
                        cmma::MatrixIdent::B,
                        8usize,
                        8usize,
                        8usize,
                        cmma::MatrixLayout::ColMajor,
                        &tile[w + 128..3072],
                        8,
                    );
                    let b3 = cmma::Matrix::<f32>::from_slice(
                        cmma::MatrixIdent::B,
                        8usize,
                        8usize,
                        8usize,
                        cmma::MatrixLayout::ColMajor,
                        &tile[w + 192..3072],
                        8,
                    );
                    cmma::execute(&a0, &b2, &c2, &c2);
                    cmma::execute(&a0, &b3, &c3, &c3);
                    if second {
                        let a1 = cmma::Matrix::<f32>::from_slice(
                            cmma::MatrixIdent::A,
                            8usize,
                            8usize,
                            8usize,
                            cmma::MatrixLayout::RowMajor,
                            &tile[x + 64..3072],
                            8,
                        );
                        cmma::execute(&a1, &b0, &c4, &c4);
                        cmma::execute(&a1, &b1, &c5, &c5);
                        cmma::execute(&a1, &b2, &c6, &c6);
                        cmma::execute(&a1, &b3, &c7, &c7);
                    }
                }
            }
            sync_cube();
        }
        if first {
            let scratch = plane * 512;
            cmma::store(
                &mut tile[scratch..3072],
                &c0,
                32,
                cmma::MatrixLayout::RowMajor,
            );
            cmma::store(
                &mut tile[scratch + 8..3072],
                &c1,
                32,
                cmma::MatrixLayout::RowMajor,
            );
            cmma::store(
                &mut tile[scratch + 16..3072],
                &c2,
                32,
                cmma::MatrixLayout::RowMajor,
            );
            cmma::store(
                &mut tile[scratch + 24..3072],
                &c3,
                32,
                cmma::MatrixLayout::RowMajor,
            );
            if second {
                cmma::store(
                    &mut tile[scratch + 256..3072],
                    &c4,
                    32,
                    cmma::MatrixLayout::RowMajor,
                );
                cmma::store(
                    &mut tile[scratch + 264..3072],
                    &c5,
                    32,
                    cmma::MatrixLayout::RowMajor,
                );
                cmma::store(
                    &mut tile[scratch + 272..3072],
                    &c6,
                    32,
                    cmma::MatrixLayout::RowMajor,
                );
                cmma::store(
                    &mut tile[scratch + 280..3072],
                    &c7,
                    32,
                    cmma::MatrixLayout::RowMajor,
                );
            }
            let out_row = row0 + plane_row + lane % 32;
            if out_row < rows {
                let end = usize::min(16, count - base - plane_route);
                for t in 0..end {
                    let id = usize::cast_from(map[route_map + 1 + base + plane_route + t]);
                    out[id * rows + out_row] = tile[scratch + t * 32 + lane % 32];
                }
            }
        }
        // All SIMD groups finish reading results before reusing the tile.
        sync_cube();
        base += 32;
    }
}
