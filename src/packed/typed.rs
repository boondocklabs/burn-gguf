use super::PackedMatmulPrecision;
use burn::tensor::{DType, Shape};
use burn_cubecl::tensor::CubeTensor;
use cubecl::{CubeCount, CubeDim, client::Client, ir::features::Plane};

use crate::{
    kernel::{
        self, DenseActivations,
        gradient::{self, ADJOINT_THREADS, ADJOINT_TOKENS},
    },
    quantized_format::{
        PackedTensor, QuantFormat,
        gguf::{
            AlignedF32, BF16, F16, F32, GGMLType, Q4_K, Q5_K, Q6_K, Q6_K_PAIR_ALIGNED_ID,
            Q6_KPairAligned, Q8_0,
        },
    },
};

mod block_matvec;
pub(super) mod fp8;
mod int8_matmul;
mod tensor_core;
pub(super) use block_matvec::{launch_pair, supports as supports_block_matvec};
pub(super) use int8_matmul::{
    activation_words, can_order_routed_mlp, pad_activations, prepare_activations,
    routed_prefill_limit as int8_routed_prefill_limit, supports_format as supports_int8,
    try_fused_intermediate,
};
pub(super) use tensor_core::{ExpertSchedule, prepare_routes, supports as supports_tensor_core};

const THREADS: usize = 128;

#[derive(Default)]
pub(super) struct RoutedOptions {
    pub precision: PackedMatmulPrecision,
    pub schedule: Option<ExpertSchedule>,
    /// Keep the gate/up activation rows in the shared schedule's order.
    pub ordered_intermediate: bool,
}

pub(super) fn supports(format: u32) -> bool {
    matches!(format, 0 | 1 | 8 | 12..=14 | 30 | Q6_K_PAIR_ALIGNED_ID)
}

pub(super) fn plane_size(client: &Client) -> Option<usize> {
    let properties = client.properties();
    let hardware = &properties.hardware;
    let plane = hardware.plane_size_max as usize;
    (plane > 0
        && THREADS.is_multiple_of(plane)
        && hardware.plane_size_min as usize == plane
        && hardware.max_units_per_cube.min(hardware.max_cube_dim.0) as usize >= THREADS
        && properties.features.plane.contains(Plane::Ops))
    .then_some(plane)
}

enum Operation {
    Embedding,
    InputAdjoint {
        expert: usize,
    },
    Matmul {
        plane: usize,
        expert: usize,
        q8_input: Option<CubeTensor>,
    },
    Routed {
        ids: CubeTensor,
        up: Option<CubeTensor>,
        experts: usize,
        expanded: bool,
        plane: usize,
        schedule: Option<ExpertSchedule>,
        ordered_intermediate: bool,
    },
}

pub(super) fn launch(
    input: CubeTensor,
    packed: CubeTensor,
    shape: Shape,
    format: u32,
    rows: usize,
    columns: usize,
    embedding: bool,
    expert: usize,
    plane: usize,
    precision: PackedMatmulPrecision,
    q8_input: Option<CubeTensor>,
) -> CubeTensor {
    // Prefer the existing 16x8x16 MMA path where available. Devices with
    // 8x8x8 cooperative matrices can also project directly from packed weights.
    if !embedding
        && precision == PackedMatmulPrecision::F16
        && !tensor_core::supports(&input.client)
        && super::matrix8::supports_half(&input, &packed, format, rows)
    {
        return super::matrix8::launch(
            input,
            packed,
            format,
            rows,
            columns,
            expert,
            shape,
            matches!(format, 12 | 13),
            false,
            true,
        );
    }
    let operation = if embedding {
        Operation::Embedding
    } else {
        Operation::Matmul {
            plane,
            expert,
            q8_input,
        }
    };
    dispatch(
        input, packed, shape, format, rows, columns, operation, precision,
    )
}

pub(super) fn launch_input_adjoint(
    grad: CubeTensor,
    packed: CubeTensor,
    shape: Shape,
    format: u32,
    rows: usize,
    columns: usize,
    expert: usize,
) -> CubeTensor {
    dispatch(
        grad,
        packed,
        shape,
        format,
        rows,
        columns,
        Operation::InputAdjoint { expert },
        PackedMatmulPrecision::F32,
    )
}

pub(super) fn launch_routed(
    input: CubeTensor,
    packed: CubeTensor,
    up: Option<CubeTensor>,
    ids: CubeTensor,
    shape: Shape,
    format: u32,
    columns: usize,
    experts: usize,
    expanded: bool,
    plane: usize,
    options: RoutedOptions,
) -> CubeTensor {
    let rows = shape[2];
    dispatch(
        input,
        packed,
        shape,
        format,
        rows,
        columns,
        Operation::Routed {
            ids,
            up,
            experts,
            expanded,
            plane,
            schedule: options.schedule,
            ordered_intermediate: options.ordered_intermediate,
        },
        options.precision,
    )
}

fn dispatch(
    input: CubeTensor,
    packed: CubeTensor,
    shape: Shape,
    format: u32,
    rows: usize,
    columns: usize,
    operation: Operation,
    precision: PackedMatmulPrecision,
) -> CubeTensor {
    let elements = shape.num_elements();
    let output = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape,
        input.client.empty(elements * 4),
        DType::F32,
    );
    if elements != 0 {
        if precision == PackedMatmulPrecision::F32
            && block_matvec::try_launch(&input, &packed, &output, rows, columns, format, &operation)
        {
            return output;
        }
        if precision == PackedMatmulPrecision::Q8
            && int8_matmul::try_launch(&input, &packed, &output, rows, columns, format, &operation)
        {
            return output;
        }
        assert!(
            !matches!(
                operation,
                Operation::Routed {
                    ordered_intermediate: true,
                    ..
                }
            ),
            "expert-ordered intermediates require the INT8 routed launcher"
        );
        let launch = match GGMLType::try_from(format) {
            Ok(GGMLType::F32)
                if matches!(operation, Operation::Matmul { expert: 0, .. })
                    && input.meta.shape()[0] > 1
                    && precision.uses_tensor_cores()
                    && packed.is_contiguous()
                    && word_aligned(&packed)
                    && packed
                        .client
                        .properties()
                        .memory
                        .alignment
                        .is_multiple_of(4) =>
            {
                launch_for::<AlignedF32>
            }
            Ok(GGMLType::F32) => launch_for::<F32>,
            Ok(GGMLType::F16) => launch_for::<F16>,
            Ok(GGMLType::BF16) => launch_for::<BF16>,
            Ok(GGMLType::Q8_0) => launch_for::<Q8_0>,
            Ok(GGMLType::Q4_K) => launch_for::<Q4_K>,
            Ok(GGMLType::Q5_K) => launch_for::<Q5_K>,
            Ok(GGMLType::Q6_K) => launch_for::<Q6_K>,
            _ if format == Q6_K_PAIR_ALIGNED_ID => launch_for::<Q6_KPairAligned>,
            _ => unreachable!("typed packed weight format {format}"),
        };
        launch(input, packed, &output, rows, columns, operation, precision);
    }
    output
}

fn word_aligned(tensor: &CubeTensor) -> bool {
    tensor.meta.num_elements().is_multiple_of(4)
        && tensor
            .handle
            .offset_start
            .unwrap_or_default()
            .is_multiple_of(4)
}

fn word_view(tensor: &CubeTensor) -> CubeTensor {
    CubeTensor::new_contiguous(
        tensor.client.clone(),
        tensor.device.clone(),
        Shape::new([tensor.meta.num_elements() / 4]),
        tensor.handle.clone(),
        DType::U32,
    )
}

fn grid(blocks: usize) -> CubeCount {
    let x = blocks.min(65535);
    CubeCount::Static(x as u32, blocks.div_ceil(x) as u32, 1)
}

fn launch_for<Q: QuantFormat>(
    input: CubeTensor,
    packed: CubeTensor,
    out: &CubeTensor,
    rows: usize,
    columns: usize,
    operation: Operation,
    precision: PackedMatmulPrecision,
) {
    let client = &out.client;
    if precision.uses_tensor_cores() && tensor_core::supports(client) {
        match &operation {
            Operation::Matmul { expert: 0, .. } => {
                tensor_core::matmul::<Q>(&input, &packed, out, rows, columns);
                return;
            }
            Operation::Routed {
                ids,
                up,
                experts,
                expanded,
                schedule,
                ..
            } => {
                tensor_core::routed::<Q>(
                    &input,
                    &packed,
                    up.as_ref(),
                    ids,
                    out,
                    rows,
                    columns,
                    *experts,
                    *expanded,
                    schedule.as_ref(),
                );
                return;
            }
            _ => {}
        }
    }

    let packed = PackedTensor::<Q>::from_bindings(packed.into_tensor_arg(), None);
    let input = input.into_tensor_arg();
    let output = out.clone().into_tensor_arg();
    let block = CubeDim::new_1d(THREADS as u32);
    // The packed backend validates storage lengths, device, shapes and dtypes.
    unsafe {
        match operation {
            Operation::Embedding => {
                let hardware = &client.properties().hardware;
                let threads =
                    THREADS.min(hardware.max_units_per_cube.min(hardware.max_cube_dim.0) as usize);
                kernel::embedding::launch_unchecked::<Q>(
                    client,
                    grid(out.meta.num_elements().div_ceil(threads)),
                    CubeDim::new_1d(threads as u32),
                    input,
                    packed,
                    output,
                    rows,
                    columns,
                );
            }
            Operation::InputAdjoint { expert } => {
                let blocks = columns.div_ceil(ADJOINT_THREADS)
                    * out.meta.shape()[0].div_ceil(ADJOINT_TOKENS);
                gradient::input_adjoint::launch_unchecked::<Q>(
                    client,
                    grid(blocks),
                    CubeDim::new_1d(ADJOINT_THREADS as u32),
                    input,
                    packed,
                    output,
                    expert * rows,
                    rows,
                    columns,
                );
            }
            Operation::Matmul { plane, expert, .. } => {
                let tokens = out.meta.shape()[0];
                let tile = if tokens == 1 { 1 } else { 4 };
                let groups = (rows * tokens.div_ceil(tile)).div_ceil(THREADS / plane);
                kernel::matmul::launch_unchecked::<Q, DenseActivations<f32>>(
                    client,
                    grid(groups),
                    block,
                    input.into(),
                    packed,
                    output,
                    expert * rows,
                    rows,
                    columns,
                    tile,
                );
            }
            Operation::Routed {
                ids,
                up,
                experts,
                expanded,
                plane,
                ..
            } => {
                let [tokens, selected]: [usize; 2] =
                    ids.meta.shape().as_slice().try_into().unwrap();
                let tile = if up.is_some() {
                    1
                } else if tokens == 1 && !expanded {
                    2
                } else {
                    4
                };
                let groups = (tokens * selected * rows.div_ceil(tile)).div_ceil(THREADS / plane);
                let ids = ids.into_tensor_arg();
                if let Some(up) = up {
                    kernel::routed_swiglu::launch_unchecked::<Q, Q, DenseActivations<f32>>(
                        client,
                        grid(groups),
                        block,
                        input.into(),
                        packed,
                        PackedTensor::<Q>::from_bindings(up.into_tensor_arg(), None),
                        ids,
                        output,
                        rows,
                        columns,
                        experts,
                        selected,
                        tile,
                    );
                } else {
                    kernel::routed_matmul::launch_unchecked::<Q, DenseActivations<f32>>(
                        client,
                        grid(groups),
                        block,
                        input.into(),
                        packed,
                        ids,
                        output,
                        rows,
                        columns,
                        experts,
                        selected,
                        expanded,
                        tile,
                    );
                }
            }
        }
    }
}
