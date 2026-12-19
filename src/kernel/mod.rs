//! CubeCL kernels for operations over packed quantized weights.

use crate::quantized_format::{PackedTensor, QuantFormat};
use cubecl::prelude::*;

mod activation;
pub mod attention;
pub(crate) mod block_matvec;
pub(crate) mod capabilities;
pub(crate) mod expert_routes;
pub(crate) mod fp8;
mod gather;
pub(crate) mod gradient;
pub(crate) mod int8_matmul;
mod routed;
mod tensor_core;

pub use activation::{
    ActivationInput, DenseActivations, DenseActivationsLaunch, Q8Activations, Q8ActivationsLaunch,
};
pub use expert_routes::{expert_route_groups, group_expert_routes};
pub use fp8::{Fp8Operand, Fp8Scales, matmul_tensor_core_fp8, supports_matmul_tensor_core_fp8};
pub use gather::embedding;
pub(crate) use routed::combine_expert_outputs;
pub use routed::{routed_matmul, routed_swiglu};

pub use tensor_core::{
    TENSOR_CORE_ROWS, TENSOR_CORE_TOKENS, TensorCoreConfig, WeightStaging, matmul_tensor_core,
    matmul_tensor_core_split_k, reduce_tensor_core_split_k, reduce_tensor_core_swiglu,
    routed_matmul_tensor_core, routed_tensor_core, supports_matmul_tensor_core,
    supports_shared_matmul_tensor_core,
};

#[cfg(test)]
mod packed_tests;

/// Multiply an activation input `[tokens, columns]` by the transpose of packed
/// weights `[rows, columns]` and write FP32 output `[tokens, rows]`.
///
/// All tensors are contiguous and weights are packed row by row in format `Q`.
/// `first_weight_row` selects the matrix within a packed expert bank.
/// Each subgroup computes one weight row for up to `tokens_per_plane` tokens.
/// Launch with whole subgroups per workgroup and at least
/// `rows * tokens.div_ceil(tokens_per_plane)`
/// subgroups. Extra subgroups exit without reading or writing tensor data.
#[cube(launch, launch_unchecked)]
pub fn matmul<Q: QuantFormat, A: ActivationInput>(
    input: &A,
    packed: &PackedTensor<Q>,
    output: &mut Tensor<f32>,
    first_weight_row: usize,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] tokens_per_plane: usize,
) {
    comptime!(assert!(rows > 0 && tokens_per_plane > 0));
    let plane = PLANE_DIM as usize;
    let planes_per_cube = CUBE_DIM as usize / plane;
    let work = CUBE_POS * planes_per_cube + PLANE_POS as usize;
    let row = work % rows;
    let token_start = (work / rows) * tokens_per_plane;
    let tokens = output.len() / rows;
    if token_start >= tokens {
        terminate!();
    }

    matmul_plane::<Q, Q, A>(
        input,
        packed,
        ComptimeOption::new_None(),
        output,
        MatmulTile {
            input_row: token_start,
            weight_row: first_weight_row + row,
            output_index: token_start * rows + row,
            remaining_rows: 1usize,
            remaining_tokens: tokens - token_start,
        },
        rows,
        columns,
        1usize,
        tokens_per_plane,
    );
}

#[derive(CubeType)]
struct MatmulTile {
    input_row: usize,
    weight_row: usize,
    output_index: usize,
    remaining_rows: usize,
    remaining_tokens: usize,
}

#[cube]
fn matmul_plane<G: QuantFormat, U: QuantFormat, A: ActivationInput>(
    input: &A,
    packed: &PackedTensor<G>,
    up: ComptimeOption<&PackedTensor<U>>,
    output: &mut Tensor<f32>,
    tile: MatmulTile,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] rows_per_plane: usize,
    #[comptime] tokens_per_plane: usize,
) {
    let weight_base = tile.weight_row * columns;
    let lane = UNIT_POS_PLANE as usize;
    let count = comptime!(rows_per_plane * tokens_per_plane);
    let mut partials = Array::<f32>::new(count);
    let mut up_partials = Array::<f32>::new(count);
    #[unroll]
    for i in 0..count {
        partials[i] = 0.0f32;
        if comptime!(up.is_some()) {
            up_partials[i] = 0.0f32;
        }
    }

    let mut column = lane;
    while column < columns {
        let mut activations = Array::<f32>::new(tokens_per_plane);
        #[unroll]
        for token in 0..tokens_per_plane {
            if comptime!(tokens_per_plane == 1) || token < tile.remaining_tokens {
                activations[token] =
                    A::load::<f32>(input, (tile.input_row + token) * columns + column);
            }
        }
        #[unroll]
        for row in 0..rows_per_plane {
            if comptime!(rows % rows_per_plane == 0) || row < tile.remaining_rows {
                let index = weight_base + row * columns + column;
                let weight = packed.dequantize::<f32>(index);
                let mut up_weight = 0.0f32;
                if comptime!(up.is_some()) {
                    up_weight = up.unwrap().dequantize::<f32>(index);
                }
                #[unroll]
                for token in 0..tokens_per_plane {
                    if comptime!(tokens_per_plane == 1) || token < tile.remaining_tokens {
                        let i = row * tokens_per_plane + token;
                        partials[i] += activations[token] * weight;
                        if comptime!(up.is_some()) {
                            up_partials[i] += activations[token] * up_weight;
                        }
                    }
                }
            }
        }
        column += PLANE_DIM as usize;
    }

    #[unroll]
    for row in 0..rows_per_plane {
        #[unroll]
        for token in 0..tokens_per_plane {
            let i = row * tokens_per_plane + token;
            let sum = plane_sum(partials[i]);
            let write = lane == 0
                && (comptime!(rows % rows_per_plane == 0) || row < tile.remaining_rows)
                && (comptime!(tokens_per_plane == 1) || token < tile.remaining_tokens);
            let index = tile.output_index + token * rows + row;
            if comptime!(up.is_some()) {
                let up_sum = plane_sum(up_partials[i]);
                if write {
                    output[index] = (sum / (1.0f32 + (-sum).exp())) * up_sum;
                }
            } else if write {
                output[index] = sum;
            }
        }
    }
}

#[cfg(all(
    test,
    any(feature = "cuda", all(feature = "metal", target_os = "macos"))
))]
mod tests {
    use super::*;
    use crate::{
        loader::{decode_tensor, tests::quant_fixture},
        quantized_format::gguf::{GgufFormat, Q4_K, Q5_K},
    };
    use burn::tensor::{DType, Shape};
    use burn_cubecl::tensor::CubeTensor;

    fn check_matmul<Q: QuantFormat + GgufFormat>(device: &cubecl::Device, bits: usize) {
        let (tokens, rows, columns) = (5usize, 3, 256);
        let (bytes, _) = quant_fixture(bits);
        let weights = decode_tensor(&bytes, Shape::new([rows, columns]), Q::GGML_TYPE)
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let input: Vec<f32> = (0..tokens * columns)
            .map(|i| ((i * 7 % 29) as f32 - 14.0) / 16.0)
            .collect();
        let input_bytes: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
        let client = device.client();
        let tensor = |shape, dtype, handle| {
            CubeTensor::new_contiguous(client.clone(), device.clone(), shape, handle, dtype)
        };
        let input_gpu = tensor(
            Shape::new([tokens, columns]),
            DType::F32,
            client.create_from_slice(&input_bytes),
        );
        let packed = tensor(
            Shape::new([bytes.len()]),
            DType::U8,
            client.create_from_slice(&bytes),
        );
        let plane = client.properties().hardware.plane_size_max as usize;
        let threads = 128;
        let unwritten = f32::NAN.to_le_bytes().repeat(tokens * rows);
        for tile in [1, 2, 4] {
            let output = tensor(
                Shape::new([tokens, rows]),
                DType::F32,
                client.create_from_slice(&unwritten),
            );
            let groups = (tokens.div_ceil(tile) * rows).div_ceil(threads / plane);
            let grid_x = groups.min(2);
            let grid_y = groups.div_ceil(grid_x);
            matmul::launch::<Q, DenseActivations<f32>>(
                &client,
                CubeCount::Static(grid_x as u32, grid_y as u32, 1),
                CubeDim::new_1d(threads as u32),
                input_gpu.clone().into_tensor_arg().into(),
                PackedTensor::<Q>::from_bindings(packed.clone().into_tensor_arg(), None),
                output.clone().into_tensor_arg(),
                0,
                rows,
                columns,
                tile,
            );

            let actual = client.read_one(output.handle).unwrap();
            assert_eq!(actual.len(), tokens * rows * 4);
            for (index, bytes) in actual.chunks_exact(4).enumerate() {
                let token = index / rows;
                let row = index % rows;
                let input_row = &input[token * columns..(token + 1) * columns];
                let weight_row = &weights[row * columns..(row + 1) * columns];
                let expected: f32 = input_row.iter().zip(weight_row).map(|(x, w)| x * w).sum();
                let value = f32::from_le_bytes(bytes.try_into().unwrap());
                assert_eq!(
                    value,
                    expected,
                    "{:?} tile {tile} token {token} row {row}",
                    Q::GGML_TYPE
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn packed_matmul_matches_dense_cuda() {
        let device = cubecl::Device::cuda(0).unwrap();
        check_matmul::<Q4_K>(&device, 4);
        check_matmul::<Q5_K>(&device, 5);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires Metal"]
    fn packed_matmul_matches_dense_metal() {
        let device = cubecl::Device::metal(Default::default()).unwrap();
        check_matmul::<Q4_K>(&device, 4);
        check_matmul::<Q5_K>(&device, 5);
    }
}
