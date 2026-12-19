//! Packed CubeCL cooperative-matrix projections using 8x8x8 tiles.
//! The last token tile uses padded storage while retaining the logical output shape.
use super::{CubeTensor, DType, Shape, portable::basic_weight as weight};
use cubecl::prelude::*;
use half::f16;

pub(super) fn supports_matrix(input: &CubeTensor, kind: cubecl::ir::FloatKind) -> bool {
    supports_client(&input.client, kind)
}

pub(super) fn supports_client(
    client: &cubecl::client::Client,
    kind: cubecl::ir::FloatKind,
) -> bool {
    client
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

/// The packed staging routines read 16-bit words and distribute each output
/// tile over four or eight 32-lane planes.
pub(super) fn supports_half(
    input: &CubeTensor,
    packed: &CubeTensor,
    format: u32,
    rows: usize,
) -> bool {
    let hw = &input.client.properties().hardware;
    let tokens = input.meta.shape()[0];
    matches!(format, 8 | 12 | 13)
        && tokens >= 16
        && rows.is_multiple_of(32)
        && hw.plane_size_min == 32
        && hw.plane_size_max == 32
        && hw.max_units_per_cube.min(hw.max_cube_dim.0) >= 256
        && hw.max_shared_memory_size >= 6144
        && packed
            .handle
            .offset_start
            .unwrap_or_default()
            .is_multiple_of(2)
        && input.client.properties().memory.alignment.is_multiple_of(2)
        && supports_matrix(input, cubecl::ir::FloatKind::F16)
}

pub(super) fn launch(
    input: CubeTensor,
    packed: CubeTensor,
    format: u32,
    rows: usize,
    columns: usize,
    expert: usize,
    shape: Shape,
    packed_k: bool,
    wide: bool,
    half: bool,
) -> CubeTensor {
    let count = shape.num_elements();
    let tokens = count / rows;
    let direct = rows.is_multiple_of(32);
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
    let kernel_output = CubeTensor::new_contiguous(
        output.client.clone(),
        output.device.clone(),
        Shape::new([physical_count / rows, rows]),
        output.handle.clone(),
        DType::F32,
    );
    let groups = (count / rows).div_ceil(token_rows) * rows.div_ceil(if wide { 64 } else { 32 });
    let grid_x = groups.min(65535);
    let words = CubeTensor::new_contiguous(
        packed.client.clone(),
        packed.device.clone(),
        Shape::new([packed.meta.num_elements() / 2]),
        packed.handle.clone(),
        DType::U16,
    );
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

    output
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
    let c00 = routed_matrix_accumulator();
    let c01 = routed_matrix_accumulator();
    let c10 = routed_matrix_accumulator();
    let c11 = routed_matrix_accumulator();
    let c02 = routed_matrix_accumulator();
    let c03 = routed_matrix_accumulator();
    let c12 = routed_matrix_accumulator();
    let c13 = routed_matrix_accumulator();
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
