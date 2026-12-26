use burn_cubecl::tensor::CubeTensor;
use cubecl::{CubeCount, CubeDim};

use super::{Operation, THREADS, word_aligned, word_view};
use crate::quantized_format::QuantFormat;
use crate::{
    kernel,
    quantized_format::gguf::{
        Q4_K, Q6_K, Q6_K_PAIR_ALIGNED_ID, Q6_KPairAligned, block_dot::BlockDotFormat,
    },
};

const PLANE: usize = 32;
const MAX_BATCH: usize = 8;

pub(in crate::packed) fn supports(format: u32) -> bool {
    matches!(format, 12 | 14 | Q6_K_PAIR_ALIGNED_ID)
}

pub(in crate::packed) fn launch_counted(
    input: CubeTensor,
    packed: CubeTensor,
    ids: CubeTensor,
    format: u32,
    rows: usize,
    columns: usize,
) -> CubeTensor {
    let launch = match format {
        12 => kernel::block_matvec::counted_head::launch_unchecked::<Q4_K>,
        14 => kernel::block_matvec::counted_head::launch_unchecked::<Q6_K>,
        Q6_K_PAIR_ALIGNED_ID => {
            kernel::block_matvec::counted_head::launch_unchecked::<Q6_KPairAligned>
        }
        _ => unreachable!(),
    };
    assert_eq!(super::plane_size(&input.client), Some(PLANE));
    assert_eq!(ids.meta.shape().as_slice(), [rows + 1]);
    assert_eq!(input.meta.shape().as_slice(), [1, columns]);
    assert_eq!(input.dtype, super::DType::F32);
    assert_eq!(ids.dtype, super::DType::I32);
    assert_eq!(packed.dtype, super::DType::U8);
    let (block, bytes) = crate::packed::format_layout(format).unwrap();
    assert!(columns.is_multiple_of(block) && block == 256 && word_aligned(&packed));
    assert_eq!(packed.meta.num_elements(), rows * (columns / block) * bytes);
    input.assert_is_on_same_device(&packed);
    input.assert_is_on_same_device(&ids);
    let output = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        super::Shape::new([rows]),
        input.client.empty(rows * size_of::<f32>()),
        super::DType::F32,
    );
    // Two planes per group. A bounded grid covers wide domains by striding.
    // All row IDs and the count are range checked in the kernel.
    unsafe {
        launch(
            &input.client,
            CubeCount::new_1d(rows.div_ceil(2).min(8192) as u32),
            CubeDim::new_1d(64),
            input.clone().into_tensor_arg(),
            word_view(&packed).into_tensor_arg(),
            ids.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            columns,
            can_vectorize(&input),
        );
    }
    output
}

pub(in crate::packed) fn launch_routed_down(
    input: CubeTensor,
    packed: CubeTensor,
    ids: CubeTensor,
    weights: CubeTensor,
    format: u32,
    rows: usize,
    columns: usize,
    experts: usize,
) -> CubeTensor {
    let launch = match format {
        12 => kernel::block_matvec::routed_down::launch_unchecked::<Q4_K>,
        14 => kernel::block_matvec::routed_down::launch_unchecked::<Q6_K>,
        Q6_K_PAIR_ALIGNED_ID => {
            kernel::block_matvec::routed_down::launch_unchecked::<Q6_KPairAligned>
        }
        _ => unreachable!(),
    };
    let tokens = ids.meta.shape()[0];
    assert_eq!(ids.meta.shape().as_slice(), [tokens, 8]);
    assert_eq!(weights.meta.shape(), ids.meta.shape());
    assert_eq!(input.meta.shape().as_slice(), [tokens, 8, columns]);
    input.assert_is_on_same_device(&packed);
    input.assert_is_on_same_device(&weights);
    input.assert_is_on_same_device(&ids);
    assert!(word_aligned(&packed));
    let shape = super::Shape::new([tokens, rows]);
    let output = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        shape,
        input.client.empty(tokens * rows * size_of::<f32>()),
        super::DType::F32,
    );
    // PackedWeight validates all matrix dimensions at upload. Each block
    // covers one output and every warp validates its experts before loading.
    unsafe {
        launch(
            &input.client,
            matvec_grid(&input, tokens * rows),
            CubeDim::new_1d(64),
            input.clone().into_tensor_arg(),
            word_view(&packed).into_tensor_arg(),
            ids.into_tensor_arg(),
            weights.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            format == 12 && can_vectorize(&packed),
            tokens == 2 && rows.is_multiple_of(64) && format != 12,
            rows,
            columns,
            experts,
            can_vectorize(&input),
        );
    }
    output
}

pub(in crate::packed) fn launch_qkv(
    input: &CubeTensor,
    weights: [&CubeTensor; 3],
    [q_out, k_out, v_out]: [&CubeTensor; 3],
    v_format: u32,
) -> bool {
    let launch = match v_format {
        12 => kernel::block_matvec::matvec_qkv::launch_unchecked::<Q4_K, Q4_K>,
        14 => kernel::block_matvec::matvec_qkv::launch_unchecked::<Q4_K, Q6_K>,
        Q6_K_PAIR_ALIGNED_ID => {
            kernel::block_matvec::matvec_qkv::launch_unchecked::<Q4_K, Q6_KPairAligned>
        }
        _ => return false,
    };
    if !weights.into_iter().all(word_aligned) {
        return false;
    }
    let [q, k, v] = weights;
    let q_rows = q_out.meta.shape()[1];
    let kv_rows = k_out.meta.shape()[1];
    let blocks = (q_rows + 2 * kv_rows).div_ceil(THREADS / PLANE);
    // Each plane handles a complete projected row. The caller has checked
    // the three packed layouts and their shared input width.
    unsafe {
        launch(
            &input.client,
            matvec_grid(input, blocks),
            CubeDim::new_1d(THREADS as u32),
            input.clone().into_tensor_arg(),
            word_view(q).into_tensor_arg(),
            word_view(k).into_tensor_arg(),
            word_view(v).into_tensor_arg(),
            q_out.clone().into_tensor_arg(),
            k_out.clone().into_tensor_arg(),
            v_out.clone().into_tensor_arg(),
            q_rows,
            kv_rows,
            input.meta.shape()[1],
            input.meta.shape()[0],
            can_vectorize(input),
            input.meta.shape()[0] > 1
                && crate::target::Target::cube(&input.device) == crate::target::Target::Cuda
                && weights.into_iter().all(can_vectorize),
        );
    }
    true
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
    let bf16 = format == super::GGMLType::BF16 as u32;
    if (bf16 || format == super::GGMLType::Q8_0 as u32)
        && let Operation::Matmul {
            plane: PLANE,
            expert,
            ..
        } = operation
        && input.meta.shape()[0] <= MAX_BATCH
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
        // 128-column tiles, and extra planes exit before accessing storage.
        unsafe {
            if bf16 {
                kernel::block_matvec::matvec_bf16::launch_unchecked(
                    &input.client,
                    matvec_grid(input, rows.div_ceil(THREADS / PLANE)),
                    CubeDim::new_1d(THREADS as u32),
                    input.clone().into_tensor_arg(),
                    words.into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    rows * expert,
                    rows,
                    columns,
                    input.meta.shape()[0],
                );
            } else {
                kernel::block_matvec::matvec_q8::launch_unchecked(
                    &input.client,
                    matvec_grid(input, rows.div_ceil(THREADS / PLANE)),
                    CubeDim::new_1d(THREADS as u32),
                    input.clone().into_tensor_arg(),
                    words.into_tensor_arg(),
                    output.clone().into_tensor_arg(),
                    rows * expert,
                    rows,
                    columns,
                    input.meta.shape()[0],
                    can_vectorize(input),
                );
            }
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
        if input.meta.shape()[0] > MAX_BATCH || !word_aligned(packed) {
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
        } if input.meta.shape()[0] <= MAX_BATCH => (None, None, *expert, 0, false),
        Operation::Routed {
            plane: PLANE,
            ids,
            up,
            experts,
            expanded,
            ..
        } if ids.meta.shape()[0] <= MAX_BATCH && up.as_ref().is_none_or(word_aligned) => {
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
    let rows = output.meta.shape()[1];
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
    let blocks = (output.meta.num_elements() * partitions).div_ceil(threads / PLANE);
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
    let tokens = input.meta.shape()[0];
    if ids.is_none() && tokens > 1 {
        unsafe {
            kernel::block_matvec::matvec_batch::launch_unchecked::<Q>(
                &input.client,
                matvec_grid(input, rows.div_ceil(THREADS / PLANE)),
                CubeDim::new_1d(THREADS as u32),
                input.clone().into_tensor_arg(),
                word_view(packed).into_tensor_arg(),
                output.clone().into_tensor_arg(),
                expert * rows,
                rows,
                columns,
                tokens,
                can_vectorize(input),
                crate::target::Target::cube(&input.device) == crate::target::Target::Cuda
                    && can_vectorize(packed),
            );
        }
        return;
    }
    let routed_cuda =
        ids.is_some() && crate::target::Target::cube(&input.device) == crate::target::Target::Cuda;
    let batch = ids.map_or(0, |ids| ids.meta.shape()[0]);
    if let (Some(up), Some(ids)) = (up, ids)
        && routed_cuda
        && !expanded
        && Q::BLOCK_LAYOUT == Q4_K::BLOCK_LAYOUT
        && ids.meta.shape()[1] == 8
        && (batch == 1 || batch.is_multiple_of(2))
        && can_vectorize(input)
        && can_vectorize(packed)
        && can_vectorize(up)
    {
        // Pairing trades registers for fewer Q4_K loads. On Ada this pays
        // off for 32 and 64 routes. Leave 16 routes opt-in and keep other
        // shapes on the original path. Resolve once, outside graph replay.
        static REUSE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        let reuse = matches!(batch, 2 | 4 | 8)
            && REUSE
                .get_or_init(
                    || match std::env::var("BURN_GGUF_CUDA_EXPERT_REUSE").as_deref() {
                        Ok("1") => Some(true),
                        Ok("0") => Some(false),
                        _ => None,
                    },
                )
                .unwrap_or(batch >= 4);
        // Eight routes guarantee complete two- or four-warp groups, including
        // when the number of rows per expert is odd.
        let warps = if reuse { 4 } else { 2 };
        let blocks = output.meta.num_elements() / if batch == 1 { 1 } else { warps };
        unsafe {
            kernel::block_matvec::routed_gate_up::launch_unchecked(
                &input.client,
                matvec_grid(input, blocks),
                CubeDim::new_1d((32 * warps) as u32),
                input.clone().into_tensor_arg(),
                word_view(packed).into_tensor_arg(),
                word_view(up).into_tensor_arg(),
                ids.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                rows,
                columns,
                experts,
                batch == 1,
                if reuse { batch * 8 } else { 0 },
            );
        }
        return;
    }
    // On down projections, interleave stripes to reuse expert weights.
    // Wider Q4_K batches favor the original contiguous traversal.
    let interleave = routed_cuda
        && expanded
        && rows.is_multiple_of(64)
        && batch > 1
        && (batch == 2 || Q::BLOCK_LAYOUT != Q4_K::BLOCK_LAYOUT);
    let threads = if interleave || (routed_cuda && batch == 1) {
        2 * PLANE
    } else {
        THREADS
    };
    let blocks = output.meta.num_elements().div_ceil(threads / PLANE);
    unsafe {
        kernel::block_matvec::matvec::launch_unchecked::<Q>(
            &input.client,
            matvec_grid(input, blocks),
            CubeDim::new_1d(threads as u32),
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
            interleave,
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
