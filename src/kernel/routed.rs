use super::capabilities;
use super::{ActivationInput, MatmulTile, matmul_plane};
use crate::quantized_format::{PackedTensor, QuantFormat};
use burn::{
    backend::{Dispatch, backend_extension, tensor::FloatTensor},
    tensor::{DType, Shape, Tensor as BurnTensor},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;

const EXPERT_REDUCTION_LANES: usize = 4;
const EXPERT_OUTPUT_VECTOR: usize = 4;
const MIN_EXPERT_OUTPUT_ELEMENTS: usize = 64 * 1024;
const MIN_EXPERT_ROW_WIDTH: usize = EXPERT_OUTPUT_VECTOR * 32;

/// Combine `[tokens, selected, rows]` expert outputs with per-token weights.
pub(crate) fn combine_expert_outputs(
    outputs: BurnTensor<3>,
    weights: BurnTensor<2>,
    decode: bool,
) -> BurnTensor<3> {
    let [tokens, selected, rows] = outputs.dims();
    assert_eq!(weights.dims(), [tokens, selected]);
    // Keep the same ordered reduction for every row of graph verification.
    // Ordinary short prefill retains the backend reduction.
    let ordered = decode || tokens == 1;
    if rows >= MIN_EXPERT_ROW_WIDTH
        && rows.is_multiple_of(EXPERT_OUTPUT_VECTOR)
        && (EXPERT_REDUCTION_LANES..=16).contains(&selected)
        && selected.is_multiple_of(EXPERT_REDUCTION_LANES)
        && tokens.checked_mul(rows).is_some_and(|n| {
            (ordered || n >= MIN_EXPERT_OUTPUT_ELEMENTS) && n <= u32::MAX as usize / selected
        })
        && capabilities::client(&outputs.device())
            .is_some_and(|c| capabilities::workgroup(&c, 128, 0))
        && outputs.dtype() == DType::F32
        && weights.dtype() == DType::F32
        && !outputs.is_autodiff()
        && !weights.is_autodiff()
    {
        return BurnTensor::from_dispatch(Dispatch::combine_experts(
            outputs.into_dispatch(),
            weights.into_dispatch(),
            ordered,
        ));
    }
    (outputs * weights.unsqueeze_dim::<3>(2)).sum_dim(1)
}

#[backend_extension(Cube, Fusion)]
trait ExpertCombineBackend: burn::backend::Backend {
    #[fusion(meta = |outputs, _weights, _ordered| {
        let mut reduced = outputs.clone();
        reduced.shape[1] = 1;
        reduced
    })]
    fn combine_experts(
        outputs: FloatTensor<Self>,
        weights: FloatTensor<Self>,
        ordered: bool,
    ) -> FloatTensor<Self>;
}

impl ExpertCombineBackend for CubeBackend {
    fn combine_experts(outputs: CubeTensor, weights: CubeTensor, ordered: bool) -> CubeTensor {
        let outputs = into_contiguous(outputs);
        let weights = into_contiguous(weights);
        let [tokens, selected, rows] = [0, 1, 2].map(|dim| outputs.meta.shape()[dim]);
        let count = tokens * rows;
        let output = CubeTensor::new_contiguous(
            outputs.client.clone(),
            outputs.device.clone(),
            Shape::new([tokens, 1, rows]),
            outputs.client.empty(count * size_of::<f32>()),
            DType::F32,
        );
        let threads = 128;
        let vector_bytes = (EXPERT_OUTPUT_VECTOR * size_of::<f32>()) as u64;
        let vector_aligned = outputs
            .client
            .properties()
            .memory
            .alignment
            .is_multiple_of(vector_bytes)
            && outputs
                .handle
                .offset_start
                .unwrap_or_default()
                .is_multiple_of(vector_bytes);
        let width = if vector_aligned {
            EXPERT_OUTPUT_VECTOR
        } else {
            1
        };
        let workgroups = (count / width).div_ceil(threads);
        let grid_x = workgroups.min(65535);
        unsafe {
            combine_experts_kernel::launch_unchecked(
                &outputs.client,
                CubeCount::Static(grid_x as u32, workgroups.div_ceil(grid_x) as u32, 1),
                CubeDim::new_1d(threads as u32),
                width,
                outputs.clone().into_tensor_arg(),
                weights.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows / width,
                selected,
                ordered,
            );
        }
        output
    }
}

#[cube(launch_unchecked, no_contraction)]
fn combine_experts_kernel<N: Size>(
    experts: &Tensor<f32>,
    weights: &Tensor<f32>,
    output: &mut Tensor<f32>,
    #[comptime] vectors_per_row: usize,
    #[comptime] selected: usize,
    #[comptime] ordered: bool,
) {
    let i = ABSOLUTE_POS as usize;
    let len = output.len();
    let output = (&mut output[0..len])
        .as_vectorized_mut()
        .with_vector_size_mut::<N>();
    if i >= output.len() {
        terminate!();
    }
    let experts = experts.as_slice().as_vectorized().with_vector_size::<N>();
    let token = i / vectors_per_row;
    let row = i % vectors_per_row;
    let first = token * selected;
    if comptime!(ordered) {
        // Keep the FP32 accumulation ordered across the decoded token's routes.
        let mut sum = Vector::<f32, N>::new(0.0f32);
        #[unroll]
        for route in 0..selected {
            sum += experts[(first + route) * vectors_per_row + row]
                * Vector::new(weights[first + route]);
        }
        output[i] = sum;
        terminate!();
    }
    let mut partials = Array::<Vector<f32, N>>::new(EXPERT_REDUCTION_LANES);
    // Keep the strided partials and ascending shuffle order of the
    // four-lane FP32 reduction used for wide expert output rows.
    #[unroll]
    for lane in 0usize..EXPERT_REDUCTION_LANES {
        let mut sum = Vector::<f32, N>::new(0.0f32);
        #[unroll]
        for group in 0usize..comptime!(selected / EXPERT_REDUCTION_LANES) {
            let expert = first + group * EXPERT_REDUCTION_LANES + lane;
            sum += experts[expert * vectors_per_row + row] * Vector::new(weights[expert]);
        }
        partials[lane] = sum;
    }
    output[i] = (partials[0] + partials[1]) + (partials[2] + partials[3]);
}

/// Multiply one input row by the packed expert matrix selected by each route.
///
/// Expert weights are packed in [experts, rows, columns] order. IDs are
/// [tokens, selected] and FP32 output is [tokens, selected, rows]. Use
/// [tokens, columns] input for shared activations or [tokens * selected, columns]
/// with expanded input. Invalid expert IDs produce NaNs.
///
/// Launch whole subgroups with plane reductions and at least
/// tokens * selected * ceil(rows / rows_per_plane) subgroups.
#[cube(launch, launch_unchecked)]
pub fn routed_matmul<Q: QuantFormat, A: ActivationInput>(
    input: &A,
    packed: &PackedTensor<Q>,
    ids: &Tensor<i32>,
    output: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] experts: usize,
    #[comptime] selected: usize,
    #[comptime] expanded: bool,
    #[comptime] rows_per_plane: usize,
) {
    routed_dot::<Q, Q, A>(
        input,
        packed,
        ComptimeOption::new_None(),
        ids,
        output,
        rows,
        columns,
        experts,
        selected,
        expanded,
        rows_per_plane,
    );
}

/// Apply SiLU to a routed gate projection and multiply by the routed up projection.
///
/// Both packed tensors use the same expert shape and can have different formats.
/// Input is [tokens, columns]. IDs, output, and launch geometry match routed_matmul.
#[cube(launch, launch_unchecked)]
pub fn routed_swiglu<G: QuantFormat, U: QuantFormat, A: ActivationInput>(
    input: &A,
    gate: &PackedTensor<G>,
    up: &PackedTensor<U>,
    ids: &Tensor<i32>,
    output: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] experts: usize,
    #[comptime] selected: usize,
    #[comptime] rows_per_plane: usize,
) {
    routed_dot::<G, U, A>(
        input,
        gate,
        ComptimeOption::Some(up),
        ids,
        output,
        rows,
        columns,
        experts,
        selected,
        false,
        rows_per_plane,
    );
}

#[cube]
fn routed_dot<G: QuantFormat, U: QuantFormat, A: ActivationInput>(
    input: &A,
    gate: &PackedTensor<G>,
    up: ComptimeOption<&PackedTensor<U>>,
    ids: &Tensor<i32>,
    output: &mut Tensor<f32>,
    #[comptime] rows: usize,
    #[comptime] columns: usize,
    #[comptime] experts: usize,
    #[comptime] selected: usize,
    #[comptime] expanded: bool,
    #[comptime] rows_per_plane: usize,
) {
    comptime!(assert!(
        rows > 0 && columns > 0 && selected > 0 && rows_per_plane > 0
    ));
    let plane = PLANE_DIM as usize;
    let planes_per_cube = CUBE_DIM as usize / plane;
    let tile = CUBE_POS * planes_per_cube + PLANE_POS as usize;
    let tiles_per_route = comptime!(rows.div_ceil(rows_per_plane));
    let route = tile / tiles_per_route;
    if route >= ids.len() {
        terminate!();
    }

    let lane = UNIT_POS_PLANE as usize;
    let row = (tile % tiles_per_route) * rows_per_plane;
    let output_base = route * rows + row;
    let id = ids[route];
    if id < 0 || usize::cast_from(id) >= experts {
        if lane == 0 {
            #[unroll]
            for offset in 0..rows_per_plane {
                if comptime!(rows % rows_per_plane == 0) || row + offset < rows {
                    output[output_base + offset] = f32::reinterpret(0x7fc00000u32);
                }
            }
        }
        terminate!();
    }

    let input_row = if comptime!(expanded) {
        route
    } else {
        route / selected
    };
    matmul_plane::<G, U, A>(
        input,
        gate,
        up,
        output,
        MatmulTile {
            input_row,
            weight_row: usize::cast_from(id) * rows + row,
            output_index: output_base,
            remaining_rows: rows - row,
            remaining_tokens: 1usize,
        },
        rows,
        columns,
        rows_per_plane,
        1usize,
    );
}
