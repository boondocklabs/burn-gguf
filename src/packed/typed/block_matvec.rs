use burn_cubecl::tensor::CubeTensor;
use cubecl::{CubeCount, CubeDim};

use super::{Operation, THREADS, word_aligned, word_view};
use crate::{
    kernel,
    quantized_format::gguf::{
        Q4_K, Q6_K, Q6_K_PAIR_ALIGNED_ID, Q6_KPairAligned, block_dot::BlockDotFormat,
    },
};

const PLANE: usize = 32;

pub(in crate::packed) fn supports(format: u32) -> bool {
    matches!(format, 12 | 14 | Q6_K_PAIR_ALIGNED_ID)
}

pub(in crate::packed) fn launch_pair(
    input: &CubeTensor,
    weights: [&CubeTensor; 2],
    outputs: [&CubeTensor; 2],
    columns: usize,
    format: u32,
) -> bool {
    let launch = match format {
        12 => launch_dense_pair::<Q4_K>,
        14 => launch_dense_pair::<Q6_K>,
        Q6_K_PAIR_ALIGNED_ID => launch_dense_pair::<Q6_KPairAligned>,
        _ => return false,
    };
    if !weights.into_iter().all(word_aligned) {
        return false;
    }
    launch(input, weights, outputs, columns);
    true
}

pub(super) fn try_launch(
    input: &CubeTensor,
    packed: &CubeTensor,
    output: &CubeTensor,
    rows: usize,
    columns: usize,
    format: u32,
    operation: &Operation,
) -> bool {
    if format == super::GGMLType::Q8_0 as u32
        && let Operation::Matmul {
            plane: PLANE,
            expert,
            ..
        } = operation
        && input.meta.shape()[0] == 1
        && columns.is_multiple_of(128)
        && crate::packed::simd32::word_aligned(packed, 2)
        && input
            .client
            .features()
            .supports_type(cubecl::ir::UIntKind::U16)
        && input
            .client
            .features()
            .supports_type(cubecl::ir::FloatKind::F16)
    {
        let words = CubeTensor::new_contiguous(
            packed.client.clone(),
            packed.device.clone(),
            super::Shape::new([packed.meta.num_elements() / 2]),
            packed.handle.clone(),
            super::DType::U16,
        );
        // The packed dispatch checks storage bounds. Each plane reads whole
        // Q8_0 blocks, and any extra planes exit before accessing storage.
        unsafe {
            kernel::block_matvec::matvec_q8::launch_unchecked(
                &input.client,
                matvec_grid(input, rows.div_ceil(THREADS / PLANE)),
                CubeDim::new_1d(THREADS as u32),
                input.clone().into_tensor_arg(),
                words.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows * expert,
                columns,
                can_vectorize(input),
            );
        }
        return true;
    }
    if format == 0 {
        let Operation::Matmul {
            plane: PLANE,
            expert,
            ..
        } = operation
        else {
            return false;
        };
        if input.meta.shape()[0] != 1 || !word_aligned(packed) {
            return false;
        }
        launch_f32(input, packed, output, rows * expert, columns);
        return true;
    }
    let launch = match format {
        12 => launch::<Q4_K>,
        14 => launch::<Q6_K>,
        Q6_K_PAIR_ALIGNED_ID => launch::<Q6_KPairAligned>,
        _ => return false,
    };
    if !columns.is_multiple_of(256) || !word_aligned(packed) {
        return false;
    }
    let (up, ids, expert, experts, expanded) = match operation {
        Operation::Matmul {
            plane: PLANE,
            expert,
            ..
        } if input.meta.shape()[0] == 1 => (None, None, *expert, 0, false),
        Operation::Routed {
            plane: PLANE,
            ids,
            up,
            experts,
            expanded,
            ..
        } if ids.meta.shape()[0] == 1 && up.as_ref().is_none_or(word_aligned) => {
            (up.as_ref(), Some(ids), 0, *experts, *expanded)
        }
        _ => return false,
    };
    launch(
        input, packed, output, up, ids, expert, rows, columns, experts, expanded,
    );
    true
}

fn launch_f32(
    input: &CubeTensor,
    packed: &CubeTensor,
    output: &CubeTensor,
    first_row: usize,
    columns: usize,
) {
    let rows = output.meta.num_elements();
    let sms = input
        .client
        .properties()
        .hardware
        .num_streaming_multiprocessors;
    let narrow = sms.is_some_and(|sms| rows <= 2 * sms as usize);
    // Narrow matrices have few independent rows. Give a row one full
    // workgroup when each subgroup will still have enough columns to process.
    let partitions = if narrow && columns >= 8 * THREADS && columns.is_multiple_of(THREADS) {
        THREADS / PLANE
    } else {
        1
    };
    let threads = if narrow { partitions * PLANE } else { THREADS };
    let blocks = (rows * partitions).div_ceil(threads / PLANE);
    unsafe {
        kernel::block_matvec::matvec_f32::launch_unchecked(
            &input.client,
            matvec_grid(input, blocks),
            CubeDim::new_1d(threads as u32),
            input.clone().into_tensor_arg(),
            word_view(packed).into_tensor_arg(),
            output.clone().into_tensor_arg(),
            first_row,
            columns,
            partitions,
        );
    }
}

fn launch<Q: BlockDotFormat>(
    input: &CubeTensor,
    packed: &CubeTensor,
    output: &CubeTensor,
    up: Option<&CubeTensor>,
    ids: Option<&CubeTensor>,
    expert: usize,
    rows: usize,
    columns: usize,
    experts: usize,
    expanded: bool,
) {
    let blocks = output.meta.num_elements().div_ceil(THREADS / PLANE);
    unsafe {
        kernel::block_matvec::matvec::launch_unchecked::<Q>(
            &input.client,
            matvec_grid(input, blocks),
            CubeDim::new_1d(THREADS as u32),
            input.clone().into_tensor_arg(),
            word_view(packed).into_tensor_arg(),
            up.map(|up| word_view(up).into_tensor_arg()).into(),
            ids.map(|ids| ids.clone().into_tensor_arg()).into(),
            output.clone().into_tensor_arg(),
            expert,
            rows,
            columns,
            experts,
            expanded,
            can_vectorize(input),
        );
    }
}

fn launch_dense_pair<Q: BlockDotFormat>(
    input: &CubeTensor,
    [left, right]: [&CubeTensor; 2],
    [left_out, right_out]: [&CubeTensor; 2],
    columns: usize,
) {
    let planes_per_cube = THREADS / PLANE;
    let left_cubes = left_out.meta.num_elements().div_ceil(planes_per_cube);
    let blocks = left_cubes + right_out.meta.num_elements().div_ceil(planes_per_cube);
    unsafe {
        kernel::block_matvec::matvec_pair::launch_unchecked::<Q>(
            &input.client,
            matvec_grid(input, blocks),
            CubeDim::new_1d(THREADS as u32),
            input.clone().into_tensor_arg(),
            word_view(left).into_tensor_arg(),
            word_view(right).into_tensor_arg(),
            left_out.clone().into_tensor_arg(),
            right_out.clone().into_tensor_arg(),
            left_cubes * planes_per_cube,
            columns,
            can_vectorize(input),
        );
    }
}

fn matvec_grid(input: &CubeTensor, blocks: usize) -> CubeCount {
    let x = blocks.min(input.client.properties().hardware.max_cube_count.0 as usize);
    CubeCount::Static(x as u32, blocks.div_ceil(x) as u32, 1)
}

fn can_vectorize(input: &CubeTensor) -> bool {
    let bytes = (4 * size_of::<f32>()) as u64;
    input
        .client
        .properties()
        .memory
        .alignment
        .is_multiple_of(bytes)
        && input
            .handle
            .offset_start
            .unwrap_or_default()
            .is_multiple_of(bytes)
}
