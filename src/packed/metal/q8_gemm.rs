//! CubeCL prefill GEMM that reads the original Q8_0 blocks. Expanded weights
//! live only in the threadgroup's 8x8 panels.
use super::{CubeTensor, DType, Shape, cmma, f16, routed_iq, supports_matrix};
use cubecl::prelude::*;

#[cube(launch_unchecked)]
fn q8_tile_gemm<F: Float>(
    input: &Tensor<Vector<f32, Const<4>>>,
    packed: &Tensor<u16>,
    output: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] expert: usize,
    #[comptime] k_blocks: usize,
) {
    let token0 = CUBE_POS_X as usize * 32;
    let row0 = CUBE_POS_Y as usize * 64;
    let lane = UNIT_POS_X as usize;
    let plane = lane / 32;
    let token = lane / 4;
    let activation_k = lane % 4 * 8;
    let weight_row = lane / 2;
    let weight_k = lane % 2 * 16;
    let a_size = comptime!(32 * 32 * k_blocks);
    let b_size = comptime!(64 * 32 * k_blocks);
    let mut a = Shared::<[F]>::new_slice(a_size);
    let mut b = Shared::<[F]>::new_slice(b_size);
    let c00 = routed_iq::routed_matrix_accumulator();
    let c01 = routed_iq::routed_matrix_accumulator();
    let c02 = routed_iq::routed_matrix_accumulator();
    let c03 = routed_iq::routed_matrix_accumulator();
    let c10 = routed_iq::routed_matrix_accumulator();
    let c11 = routed_iq::routed_matrix_accumulator();
    let c12 = routed_iq::routed_matrix_accumulator();
    let c13 = routed_iq::routed_matrix_accumulator();
    for step in 0..columns / 32 / k_blocks {
        #[unroll]
        for tile in 0..k_blocks {
            let block = step * k_blocks + tile;
            let input_idx = ((token0 + token) * columns + block * 32 + activation_k) / 4;
            let a_panel = ((tile * 4 + activation_k / 8) * 4 + token / 8) * 64 + token % 8 * 8;
            #[unroll]
            for vector in 0usize..2 {
                let values = input[input_idx + vector];
                #[unroll]
                for i in 0usize..4 {
                    a[a_panel + vector * 4 + i] = F::cast_from(values.extract(i));
                }
            }

            let offset = (((expert * rows + row0 + weight_row) * (columns / 32)) + block) * 17;
            let scale = f32::cast_from(f16::reinterpret(packed[offset]));
            #[unroll]
            for vector in 0usize..4 {
                let k = weight_k + vector * 4;
                let b_panel =
                    ((tile * 4 + k / 8) * 8 + weight_row / 8) * 64 + (k % 8) * 8 + weight_row % 8;
                #[unroll]
                for j in 0usize..2 {
                    let pair = u32::cast_from(packed[offset + 1 + k / 2 + j]);
                    let lo = (i32::cast_from(pair & 255) ^ 128) - 128;
                    let hi = (i32::cast_from(pair >> 8) ^ 128) - 128;
                    b[b_panel + j * 16] = F::cast_from(scale * f32::cast_from(lo));
                    b[b_panel + j * 16 + 8] = F::cast_from(scale * f32::cast_from(hi));
                }
            }
        }
        sync_cube();
        #[unroll]
        for k in 0..4 * k_blocks {
            let a_base = (k * 4 + plane / 2 * 2) * 64;
            let b_base = (k * 8 + plane % 2 * 4) * 64;
            let a0 = panel::<F>(&a, a_base, a_size, cmma::MatrixIdent::A);
            let a1 = panel::<F>(&a, a_base + 64, a_size, cmma::MatrixIdent::A);
            let b0 = panel::<F>(&b, b_base, b_size, cmma::MatrixIdent::B);
            let b1 = panel::<F>(&b, b_base + 64, b_size, cmma::MatrixIdent::B);
            let b2 = panel::<F>(&b, b_base + 128, b_size, cmma::MatrixIdent::B);
            let b3 = panel::<F>(&b, b_base + 192, b_size, cmma::MatrixIdent::B);
            cmma::execute(&a0, &b0, &c00, &c00);
            cmma::execute(&a0, &b1, &c01, &c01);
            cmma::execute(&a0, &b2, &c02, &c02);
            cmma::execute(&a0, &b3, &c03, &c03);
            cmma::execute(&a1, &b0, &c10, &c10);
            cmma::execute(&a1, &b1, &c11, &c11);
            cmma::execute(&a1, &b2, &c12, &c12);
            cmma::execute(&a1, &b3, &c13, &c13);
        }
        sync_cube();
    }

    let tile = (token0 + plane / 2 * 16) * rows + row0 + plane % 2 * 32;
    let end = output.len();
    let stride = rows as u32;
    let layout = cmma::MatrixLayout::RowMajor;
    cmma::store(&mut output[tile..end], &c00, stride, layout);
    cmma::store(&mut output[tile + 8..end], &c01, stride, layout);
    cmma::store(&mut output[tile + 16..end], &c02, stride, layout);
    cmma::store(&mut output[tile + 24..end], &c03, stride, layout);
    cmma::store(&mut output[tile + 8 * rows..end], &c10, stride, layout);
    cmma::store(&mut output[tile + 8 * rows + 8..end], &c11, stride, layout);
    cmma::store(&mut output[tile + 8 * rows + 16..end], &c12, stride, layout);
    cmma::store(&mut output[tile + 8 * rows + 24..end], &c13, stride, layout);
}

#[cube]
fn panel<F: Float>(
    tile: &Shared<[F]>,
    offset: usize,
    end: usize,
    #[comptime] ident: cmma::MatrixIdent,
) -> cmma::Matrix<F> {
    cmma::Matrix::<F>::from_slice(
        ident,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::RowMajor,
        &tile[offset..end],
        8,
    )
}

#[derive(Clone, Copy)]
struct Tile {
    half: bool,
    k_blocks: usize,
}

fn select_tile(
    input: &CubeTensor,
    packed: &CubeTensor,
    rows: usize,
    columns: usize,
    tokens: usize,
) -> Option<Tile> {
    static OPTIONS: std::sync::OnceLock<Option<Tile>> = std::sync::OnceLock::new();
    let options = (*OPTIONS.get_or_init(|| {
        let half = match std::env::var("BURN_GGUF_METAL_Q8_FUSED").as_deref() {
            Ok("f32") => false,
            Ok("f16") => true,
            _ => return None,
        };
        let k_blocks = if std::env::var("BURN_GGUF_METAL_Q8_FUSED_K").as_deref() == Ok("32") {
            1
        } else {
            2
        };
        Some(Tile { half, k_blocks })
    }))?;
    let kind = if options.half {
        cubecl::ir::FloatKind::F16
    } else {
        cubecl::ir::FloatKind::F32
    };
    let hardware = &input.client.properties().hardware;
    let shared_bytes = (32 + 64) * 32 * options.k_blocks * if options.half { 2 } else { 4 };
    if shared_bytes > hardware.max_shared_memory_size
        || tokens < 128
        || !tokens.is_multiple_of(32)
        || !rows.is_multiple_of(64)
        || tokens / 32 > hardware.max_cube_count.0 as usize
        || rows / 64 > hardware.max_cube_count.1 as usize
        || input.meta.num_elements() > u32::MAX as usize
        || packed.meta.num_elements() / 2 > u32::MAX as usize
        || !columns.is_multiple_of(options.k_blocks * 32)
        || !input
            .handle
            .offset_start
            .unwrap_or_default()
            .is_multiple_of(16)
        || !packed
            .handle
            .offset_start
            .unwrap_or_default()
            .is_multiple_of(2)
        || input.dtype != DType::F32
        || !supports_matrix(input, kind)
    {
        return None;
    }
    Some(options)
}

pub(super) fn try_launch(
    input: &CubeTensor,
    packed: &CubeTensor,
    rows: usize,
    columns: usize,
    expert: usize,
    shape: &Shape,
) -> Option<CubeTensor> {
    let tokens = shape[0];
    let options = select_tile(input, packed, rows, columns, tokens)?;
    let output = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape.clone(),
        input.client.empty(shape.num_elements() * 4),
        DType::F32,
    );
    let words = CubeTensor::new_contiguous(
        packed.client.clone(),
        packed.device.clone(),
        Shape::new([packed.meta.num_elements() / 2]),
        packed.handle.clone(),
        DType::U16,
    );
    let grid = CubeCount::Static((tokens / 32) as u32, (rows / 64) as u32, 1);
    let dim = CubeDim::new_1d(128);
    // Both matrix axes are complete tiles and the activation vector is
    // four contiguous floats. No shader lane reads across a GGUF block.
    macro_rules! launch {
        ($element:ty) => {
            q8_tile_gemm::launch_unchecked::<$element>(
                &input.client,
                grid,
                dim,
                input.clone().into_tensor_arg(),
                words.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows,
                columns,
                expert,
                options.k_blocks,
            )
        };
    }
    unsafe {
        if options.half {
            launch!(f16);
        } else {
            launch!(f32);
        }
    }
    Some(output)
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use crate::PackedWeight;
    use burn::tensor::{Device, DeviceKind, Shape, Tensor, TensorData};
    use half::f16;

    #[test]
    #[ignore = "requires Metal and BURN_GGUF_METAL_Q8_FUSED=f32 or f16"]
    fn q8_tile_gemm_matches_cpu() -> anyhow::Result<()> {
        let mode = std::env::var("BURN_GGUF_METAL_Q8_FUSED")?;
        assert!(matches!(mode.as_str(), "f32" | "f16"));
        let round = |v: f32| {
            if mode == "f16" {
                f16::from_f32(v).to_f32()
            } else {
                v
            }
        };
        let (tokens, rows, columns) = (128, 128, 128);
        let device = Device::wgpu_msl(DeviceKind::DefaultDevice);
        let mut raw = Vec::new();
        let mut expected_weights = Vec::new();
        for block in 0..2 * rows * columns / 32 {
            let scale = f16::from_f32((1 + block % 11) as f32 / 4096.);
            raw.extend_from_slice(&scale.to_le_bytes());
            for k in 0..32 {
                let value = ((13 * block + 17 * k) % 256) as u8;
                raw.push(value);
                expected_weights.push(round(scale.to_f32() * value as i8 as f32));
            }
        }
        let input_values: Vec<_> = (0..tokens * columns)
            .map(|i| ((i * 67 % 211) as f32 - 105.) / 113.)
            .collect();
        let input = Tensor::<2>::from_data(
            TensorData::new(input_values.clone(), [tokens, columns]),
            &device,
        );
        let packed = PackedWeight::from_gguf(&raw, Shape::new([2, rows, columns]), 8, &device)?;
        let actual = packed.matmul(input, 1).try_to_data()?.try_to_vec::<f32>()?;
        for (i, value) in actual.into_iter().enumerate() {
            let (token, row) = (i / rows, i % rows);
            let mut expected = 0.0f64;
            let mut norm = 0.0f64;
            for k in 0..columns {
                let term = f64::from(round(input_values[token * columns + k]))
                    * f64::from(expected_weights[(rows + row) * columns + k]);
                expected += term;
                norm += term.abs();
            }
            assert!(
                (f64::from(value) - expected).abs() <= 1e-5 * (1.0 + norm),
                "token {token}, row {row}, actual {value}, expected {expected}"
            );
        }
        Ok(())
    }
}
