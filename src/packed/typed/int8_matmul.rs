use burn::tensor::{DType, Shape};
use burn_cubecl::tensor::CubeTensor;
use cubecl::{CubeDim, tile::launch::CopyEngine};

use super::{
    Operation, THREADS, grid, prepare_routes, tensor_core::ROUTES_PER_GROUP, word_aligned,
    word_view,
};
use crate::{
    kernel::int8_matmul::{self as kernels, Int8Staging},
    quantized_format::gguf::{
        Q4_0, Q4_K, Q6_K, Q6_K_PAIR_ALIGNED_ID, Q6_KPairAligned, block_dot::Int8MmaFormat,
    },
};

const TOKEN_TILES_PER_WARP: usize = 2;
const STAGED_K_BLOCKS: usize = 2;
const ASYNC_STAGED_K_BLOCKS: usize = 1;
// Reuse the weight stage across every token tile in a routed group.
const ROUTED_ROW_WARPS: usize = 2;
const ROUTED_TOKEN_WARPS: usize = 1;
const DENSE_ROW_WARPS: usize = 1;
const DENSE_TOKEN_WARPS: usize = ROUTES_PER_GROUP / (kernels::TOKENS * TOKEN_TILES_PER_WARP);
const STAGED_ACTIVATION_ROW_WARPS: usize = 4;
const ORDERED_DOWN_ROW_WARPS: usize = 8;
pub(super) const LONG_PREFILL_TOKENS: usize = 4 * ROUTES_PER_GROUP;

pub(in crate::packed) fn supports_format(format: u32) -> bool {
    matches!(format, 12 | 14 | Q6_K_PAIR_ALIGNED_ID)
}

pub(in crate::packed) fn routed_prefill_limit(
    client: &cubecl::client::Client,
    format: u32,
    experts: usize,
    selected: usize,
    rows: usize,
    columns: usize,
) -> Option<usize> {
    if selected == 0
        || !supports_format(format)
        || ![rows, columns]
            .into_iter()
            .all(|n| n > 0 && n.is_multiple_of(256))
        || super::plane_size(client) != Some(32)
        || !kernels::supports(client)
    {
        return None;
    }
    // Include the FP32 routed outputs and the Q8 intermediates. Larger
    // batches let more routes share the same expert weight tiles.
    const ROUTED_WORKSPACE_BYTES: usize = 128 * 1024 * 1024;
    let elements = rows.saturating_add(columns);
    let packed_words = (elements / 32).saturating_mul(kernels::ACTIVATION_WORDS);
    let bytes_per_route = elements
        .saturating_add(packed_words)
        .saturating_mul(size_of::<f32>());
    let workspace_limit = ROUTED_WORKSPACE_BYTES / bytes_per_route / selected;
    let routes = experts.saturating_mul(2 * ROUTES_PER_GROUP);
    Some((routes / selected).min(workspace_limit).clamp(32, 1024))
}

pub(in crate::packed) fn pad_activations(tokens: usize) -> bool {
    tokens >= 2 * ROUTES_PER_GROUP
}

pub(in crate::packed) fn activation_words(
    rows: usize,
    columns: usize,
    padded: bool,
) -> Option<usize> {
    let elements = rows
        .checked_add(usize::from(padded))?
        .checked_mul(columns)?;
    u32::try_from(elements).ok()?;
    Some(elements / 32 * kernels::ACTIVATION_WORDS)
}

pub(in crate::packed) fn prepare_activations(
    input: &CubeTensor,
    padded: bool,
) -> Option<CubeTensor> {
    let words = activation_words(input.meta.shape()[0], input.meta.shape()[1], padded)?;
    let activations = CubeTensor::new_contiguous(
        input.client.clone(),
        input.device.clone(),
        Shape::new([words]),
        input.client.empty(words * 4),
        DType::U32,
    );
    unsafe {
        let vectorized = input
            .client
            .properties()
            .memory
            .alignment
            .is_multiple_of(16)
            && input
                .handle
                .offset_start
                .unwrap_or_default()
                .is_multiple_of(16);
        let elements = words / kernels::ACTIVATION_WORDS * 32;
        kernels::pack_activations::launch_unchecked(
            &input.client,
            grid((elements / kernels::ACTIVATION_PACK_VALUES_PER_LANE).div_ceil(THREADS)),
            CubeDim::new_1d(THREADS as u32),
            input.clone().into_tensor_arg(),
            activations.clone().into_tensor_arg(),
            padded,
            vectorized,
        );
    }
    Some(activations)
}

pub(in crate::packed) fn can_order_routed_mlp(
    input: &CubeTensor,
    weights: [&CubeTensor; 3],
    ids: &CubeTensor,
    formats: [u32; 2],
    rows: usize,
    columns: usize,
) -> bool {
    let tokens = ids.meta.shape()[0];
    pad_activations(tokens)
        && [rows, columns]
            .into_iter()
            .all(|n| n > 0 && n.is_multiple_of(256))
        && formats.into_iter().all(supports_format)
        && weights.into_iter().all(word_aligned)
        && activation_words(tokens, columns, true).is_some()
        && activation_words(ids.meta.num_elements(), rows, true).is_some()
        && kernels::supports(&input.client)
        && super::plane_size(&input.client) == Some(32)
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
    launch_selected(
        input, packed, output, rows, columns, format, operation, None,
    )
}

fn launch_selected(
    input: &CubeTensor,
    packed: &CubeTensor,
    output: &CubeTensor,
    rows: usize,
    columns: usize,
    format: u32,
    operation: &Operation,
    activations: Option<CubeTensor>,
) -> bool {
    let launch = match format {
        2 => launch::<Q4_0>,
        12 => launch::<Q4_K>,
        14 => launch::<Q6_K>,
        Q6_K_PAIR_ALIGNED_ID => launch::<Q6_KPairAligned>,
        _ => return false,
    };
    if !columns.is_multiple_of(256) || !word_aligned(packed) || !kernels::supports(&input.client) {
        return false;
    }
    launch(input, packed, output, rows, columns, operation, activations)
}

fn launch<Q: Int8MmaFormat>(
    input: &CubeTensor,
    packed: &CubeTensor,
    output: &CubeTensor,
    rows: usize,
    columns: usize,
    operation: &Operation,
    prepacked: Option<CubeTensor>,
) -> bool {
    // Keep masked loads for short batches where few slots of an expert tile are live.
    let tokens = match operation {
        Operation::Routed { ids, .. } => ids.meta.shape()[0],
        _ => input.meta.shape()[0],
    };
    let padded = pad_activations(tokens);
    let (up, schedule, groups, experts, divisor, routes_per_group) = match operation {
        Operation::Matmul {
            plane: 32,
            expert: 0,
            ..
        } if input.meta.shape()[0] > 1 => (
            None,
            None,
            input.meta.shape()[0].div_ceil(ROUTES_PER_GROUP),
            0,
            1,
            ROUTES_PER_GROUP,
        ),
        Operation::Routed {
            ids,
            up,
            experts,
            expanded,
            plane: 32,
            schedule,
            ..
        } if ids.meta.shape()[0] > 1 && up.as_ref().is_none_or(word_aligned) => {
            let Some(schedule) = schedule
                .clone()
                .or_else(|| prepare_routes(ids, *experts, super::PackedMatmulPrecision::Q8))
            else {
                return false;
            };
            let divisor = if *expanded { 1 } else { ids.meta.shape()[1] };
            (
                up.as_ref(),
                Some(schedule.entries),
                schedule.groups,
                *experts,
                divisor,
                schedule.routes_per_group,
            )
        }
        _ => return false,
    };

    let q8_input = match operation {
        Operation::Matmul { q8_input, .. } => q8_input.clone(),
        _ => None,
    };
    let Some(activations) = prepacked
        .or(q8_input)
        .or_else(|| prepare_activations(input, padded))
    else {
        return false;
    };
    let stage_aligned = |tensor: &CubeTensor| {
        tensor
            .handle
            .offset_start
            .unwrap_or_default()
            .is_multiple_of(kernels::STAGE_ALIGNMENT as u64)
    };
    let properties = input.client.properties();
    let shared_limit = properties.hardware.max_shared_memory_size;
    let ordered_down = matches!(
        operation,
        Operation::Routed {
            ordered_intermediate: true,
            up: None,
            ..
        }
    );
    let min_copy_columns = if ordered_down { 2 * 256 } else { 4 * 256 };
    let async_copy = tokens >= LONG_PREFILL_TOKENS
        && columns >= min_copy_columns
        && properties
            .memory
            .alignment
            .is_multiple_of(kernels::STAGE_ALIGNMENT as u64)
        && CopyEngine::AsyncCopy.runs_on(properties).is_ok();
    let tiles_per_warp = if schedule.is_some() {
        routes_per_group / (ROUTED_TOKEN_WARPS * kernels::TOKENS)
    } else {
        TOKEN_TILES_PER_WARP
    };
    let activations_per_tile = tiles_per_warp * kernels::TOKENS;
    let activation_stage_bytes =
        2 * activations_per_tile * kernels::ACTIVATION_STAGE_ROW_WORDS * size_of::<u32>()
            + size_of::<u64>();
    let hardware = &properties.hardware;
    let max_block_threads = hardware.max_units_per_cube.min(hardware.max_cube_dim.0) as usize;
    // Ordered routes share the same activation stage across a wider output tile.
    let activation_row_warps = if ordered_down
        && max_block_threads >= ORDERED_DOWN_ROW_WARPS * 32
        && rows.is_multiple_of(ORDERED_DOWN_ROW_WARPS * kernels::ROWS)
    {
        ORDERED_DOWN_ROW_WARPS
    } else {
        STAGED_ACTIVATION_ROW_WARPS
    };
    let stage_input = (schedule.is_none() || ordered_down)
        && padded
        && async_copy
        && stage_aligned(&activations)
        && max_block_threads >= activation_row_warps * 32
        && rows.is_multiple_of(activation_row_warps * kernels::ROWS)
        && activation_stage_bytes <= shared_limit;
    let (row_warps, token_warps, group_tiles) = if stage_input {
        (
            activation_row_warps,
            1,
            if ordered_down {
                groups
            } else {
                tokens.div_ceil(activations_per_tile)
            },
        )
    } else if schedule.is_some() {
        (ROUTED_ROW_WARPS, ROUTED_TOKEN_WARPS, groups)
    } else {
        (DENSE_ROW_WARPS, DENSE_TOKEN_WARPS, groups)
    };
    let staging = if stage_input {
        Int8Staging::Activations
    } else if padded
        && stage_aligned(packed)
        && up.is_some_and(stage_aligned)
        && input
            .client
            .properties()
            .memory
            .alignment
            .is_multiple_of(kernels::STAGE_ALIGNMENT as u64)
        && rows.is_multiple_of(row_warps * kernels::ROWS)
        && columns.is_multiple_of(256 * STAGED_K_BLOCKS)
        && let Some(block_words) = Q::ALIGNED_BLOCK_WORDS
    {
        let bytes_per_k_block = 2 * row_warps * kernels::ROWS * block_words * size_of::<u32>();
        // The two async buffers use the same tile storage as the synchronous
        // path. Use them for longer batches where there is enough work to overlap.
        if async_copy
            && routes_per_group == ROUTES_PER_GROUP
            && columns.is_multiple_of(256 * ASYNC_STAGED_K_BLOCKS)
            && 2 * ASYNC_STAGED_K_BLOCKS * bytes_per_k_block + size_of::<u64>() <= shared_limit
        {
            Int8Staging::Weights {
                blocks: ASYNC_STAGED_K_BLOCKS,
                asynchronous: true,
            }
        } else if STAGED_K_BLOCKS * bytes_per_k_block <= shared_limit {
            Int8Staging::Weights {
                blocks: STAGED_K_BLOCKS,
                asynchronous: false,
            }
        } else {
            Int8Staging::Direct
        }
    } else {
        Int8Staging::Direct
    };
    let packed_output = output.dtype == DType::U32;
    // With at least two groups per expert on average, Ada benefits from
    // issuing all four token tiles together. Sparse batches keep skipping
    // empty tiles, since most of their work would otherwise be padding.
    let compute_padded_tiles = packed_output
        && matches!(
            staging,
            Int8Staging::Weights {
                asynchronous: true,
                ..
            }
        )
        && Q::SCALE_GROUP == 32
        && properties.identity.fingerprint == "ptx_sm89"
        && tokens.saturating_mul(divisor) >= experts.saturating_mul(2 * ROUTES_PER_GROUP);
    // Ada supports signed m16n8k16. Keep the standard K32 operand
    // layout on other backends and for other projection shapes.
    let narrow = ordered_down
        && stage_input
        && columns == 768
        && routes_per_group == ROUTES_PER_GROUP
        && Q::SCALE_GROUP == 16
        && properties.identity.fingerprint == "ptx_sm89";
    unsafe {
        kernels::matmul::launch_unchecked::<Q>(
            &input.client,
            grid(group_tiles * rows.div_ceil(kernels::ROWS * row_warps)),
            CubeDim::new_1d((row_warps * token_warps * 32) as u32),
            activations.into_tensor_arg(),
            word_view(packed).into_tensor_arg(),
            up.map(|t| word_view(t).into_tensor_arg()).into(),
            schedule.map(CubeTensor::into_tensor_arg).into(),
            output.clone().into_tensor_arg(),
            rows,
            columns,
            experts,
            divisor,
            row_warps,
            token_warps,
            tiles_per_warp,
            padded,
            staging,
            matches!(
                operation,
                Operation::Routed {
                    ordered_intermediate: true,
                    ..
                }
            ),
            packed_output,
            compute_padded_tiles,
            narrow,
        );
    }
    true
}

pub(in crate::packed) fn try_fused_intermediate(
    input: &CubeTensor,
    gate: &CubeTensor,
    up: &CubeTensor,
    down: &CubeTensor,
    ids: &CubeTensor,
    formats: [u32; 2],
    rows: usize,
    columns: usize,
    experts: usize,
    schedule: &super::ExpertSchedule,
) -> Option<CubeTensor> {
    let [tokens, selected] = ids.meta.shape().dims::<2>();
    if tokens < LONG_PREFILL_TOKENS
        || input.meta.shape().as_slice() != [tokens, columns]
        || [gate, up, down]
            .iter()
            .any(|weight| weight.device != input.device || !weight.is_contiguous())
    {
        return None;
    }
    let routes = ids.meta.num_elements();
    u32::try_from(routes.checked_mul(columns)?).ok()?;
    let input = burn_cubecl::kernel::into_contiguous(input.clone());
    let pack_words = activation_words(routes, rows, true)?;
    let allocate = |shape: Shape, dtype| {
        CubeTensor::new_contiguous(
            input.client.clone(),
            input.device.clone(),
            shape.clone(),
            input.client.empty(shape.num_elements() * 4),
            dtype,
        )
    };
    let hidden = allocate(Shape::new([pack_words]), DType::U32);
    let routed = |up, expanded| Operation::Routed {
        ids: ids.clone(),
        up,
        experts,
        expanded,
        plane: 32,
        schedule: Some(schedule.clone()),
        ordered_intermediate: true,
    };
    if !launch_selected(
        &input,
        gate,
        &hidden,
        rows,
        columns,
        formats[0],
        &routed(Some(up.clone()), false),
        None,
    ) {
        return None;
    }
    let output = allocate(Shape::new([tokens, selected, columns]), DType::F32);
    launch_selected(
        &input,
        down,
        &output,
        columns,
        rows,
        formats[1],
        &routed(None, true),
        Some(hidden),
    )
    .then_some(output)
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::{
        loader::{
            decode_tensor,
            tests::{new_quant_fixture, quant_fixture},
        },
        packed::{PackedBackend, PackedMatmulPrecision},
        quantized_format::gguf::{GGMLType, GgufFormat, align_q6_k_pairs},
    };
    use burn_cubecl::CubeBackend;

    #[test]
    #[ignore = "requires INT8 tensor cores"]
    fn k_quant_prefill_matches_block_q8_reference_cuda() {
        check_prefill::<35, 19, 512>(Q4_K::GGML_TYPE as u32, 144, 0);
        check_prefill::<67, 19, 512>(Q4_K::GGML_TYPE as u32, 144, 0);
        check_prefill::<67, 32, 512>(Q4_K::GGML_TYPE as u32, 144, 0);
        check_prefill::<129, 64, 1024>(Q4_K::GGML_TYPE as u32, 144, 0);
        check_prefill::<35, 19, 512>(Q6_K::GGML_TYPE as u32, 210, 208);
        check_prefill::<67, 19, 512>(Q6_K::GGML_TYPE as u32, 210, 208);
        check_prefill::<67, 19, 512>(Q6_K_PAIR_ALIGNED_ID, 210, 208);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn q8_pack_subgroups_keep_codes_and_nonfinite_scales_separate_cuda() {
        let device = cubecl::Device::cuda(0).unwrap();
        let client = device.client();
        let mut values = [0.0f32; 256];
        values[0] = f32::INFINITY;
        values[32..64].fill(-127.0);
        values[64..96].fill(127.0);
        for (i, word) in values[128..192].chunks_exact_mut(4).enumerate() {
            word.fill((127 - i) as f32);
        }
        values[160..164].fill(-127.0);
        let bytes = values
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let input = CubeTensor::new_contiguous(
            client.clone(),
            device,
            Shape::new([1, 256]),
            client.create_from_slice(&bytes),
            DType::F32,
        );
        let packed = prepare_activations(&input, true).unwrap();
        let words = client
            .read_one(packed.handle)
            .unwrap()
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        for code in words[..16].chunks_exact(2) {
            assert_eq!(code, [0, 0x81818181]);
        }
        for code in words[20..36].chunks_exact(2) {
            assert_eq!(code, [0x7f7f7f7f, 0]);
        }
        assert!(f32::from_bits(words[16]).is_nan());
        assert_eq!(
            &words[17..20],
            &[0, 1.0f32.to_bits(), (-4064.0f32).to_bits()]
        );
        assert_eq!(
            &words[36..40],
            &[1.0f32.to_bits(), 4064.0f32.to_bits(), 0, 0]
        );
        // Each lane loads [group 0 low, group 1 low, group 0 high, group 1 high].
        for (lane, vector) in words[40..56].chunks_exact(4).enumerate() {
            let code = |i: usize| u32::from_le_bytes([values[128 + 4 * i] as i8 as u8; 4]);
            assert_eq!(
                vector,
                [code(lane), code(lane + 8), code(lane + 4), code(lane + 12)]
            );
        }
        assert!(words[60..].iter().all(|&word| word == 0));
    }

    fn check_prefill<const TOKENS: usize, const ROWS: usize, const COLS: usize>(
        format: u32,
        block_bytes: usize,
        scale_offset: usize,
    ) {
        const SELECTED: usize = 2;
        const EXPERTS: usize = 2;

        let device = cubecl::Device::cuda(0).unwrap();
        let client = device.client();
        if !kernels::supports(&client) {
            return;
        }
        let tensor = |shape, dtype, bytes: &[u8]| {
            CubeTensor::new_contiguous(
                client.clone(),
                device.clone(),
                shape,
                client.create_from_slice(bytes),
                dtype,
            )
        };
        let read = |output: CubeTensor| {
            client
                .read_one(output.handle)
                .unwrap()
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let packed = |experts: usize, sign: f32| {
            let blocks = experts * ROWS * (COLS / 256);
            let kind = if format == Q6_K_PAIR_ALIGNED_ID {
                GGMLType::Q6_K
            } else {
                GGMLType::try_from(format).unwrap()
            };
            let mut bytes = match kind {
                GGMLType::Q4_K => quant_fixture(4).0.repeat(blocks.div_ceil(3)),
                GGMLType::Q6_K => new_quant_fixture(Q6_K::GGML_TYPE as u32, block_bytes),
                _ => unreachable!(),
            };
            bytes.truncate(blocks * block_bytes);
            for (i, block) in bytes.chunks_exact_mut(block_bytes).enumerate() {
                let scale = half::f16::from_f32(sign * (i + 1) as f32 / 8192.0);
                block[scale_offset..scale_offset + 2].copy_from_slice(&scale.to_le_bytes());
                if format == Q4_K::GGML_TYPE as u32 {
                    block[2..4].copy_from_slice(&half::f16::from_f32(1.0 / 128.0).to_le_bytes());
                }
            }
            let weights = decode_tensor(&bytes, Shape::new([experts, ROWS, COLS]), kind)
                .unwrap()
                .try_to_vec::<f32>()
                .unwrap();
            if format == Q6_K_PAIR_ALIGNED_ID {
                align_q6_k_pairs(&mut bytes);
            }
            (
                tensor(Shape::new([bytes.len()]), DType::U8, &bytes),
                weights,
            )
        };
        let input = |tokens: usize| {
            let values: Vec<_> = (0..tokens * COLS)
                .map(|i| {
                    let amplitude = ((i / 32) % 5) as f32 / 256.0;
                    ((i * 47 % 239) as f32 - 119.0) * amplitude
                })
                .collect();
            let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            let quantized: Vec<_> = values
                .chunks_exact(32)
                .flat_map(|block| {
                    let scale = block.iter().map(|x| x.abs()).fold(0.0f32, f32::max) / 127.0;
                    block.iter().map(move |&x| {
                        if scale == 0.0 {
                            0.0
                        } else {
                            (x / scale).round_ties_even() * scale
                        }
                    })
                })
                .collect();
            (
                tensor(Shape::new([tokens, COLS]), DType::F32, &bytes),
                quantized,
            )
        };
        let dot = |x: &[f32], w: &[f32], token, row| {
            x.chunks_exact(COLS)
                .nth(token)
                .unwrap()
                .iter()
                .zip(w.chunks_exact(COLS).nth(row).unwrap())
                .map(|(&x, &w)| f64::from(x) * f64::from(w))
                .sum::<f64>()
        };
        let close = |actual: f32, expected: f64| {
            assert!(
                (f64::from(actual) - expected).abs() < 1e-4 * (1.0 + expected.abs()),
                "expected {expected}, got {actual}"
            );
        };
        let precision = PackedMatmulPrecision::Q8;
        let (shared, x) = input(TOKENS);
        let (dense, w) = packed(1usize, 1.0);
        let actual = read(CubeBackend::gguf_typed_matmul(
            shared.clone(),
            dense,
            format,
            ROWS,
            COLS,
            precision,
        ));
        for (i, actual) in actual.into_iter().enumerate() {
            close(actual, dot(&x, &w, i / ROWS, i % ROWS));
        }

        let mut ids = vec![1i32; TOKENS * SELECTED];
        ids[..3].copy_from_slice(&[0, -1, EXPERTS as i32]);
        let ids_gpu = tensor(
            Shape::new([TOKENS, SELECTED]),
            DType::I32,
            &ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        );
        let (gate, gate_weights) = packed(EXPERTS, 1.0);
        let (up, up_weights) = packed(EXPERTS, -1.0);
        let fused = read(CubeBackend::gguf_typed_routed_swiglu(
            shared,
            gate.clone(),
            up,
            ids_gpu.clone(),
            format,
            ROWS,
            COLS,
            EXPERTS,
            precision,
        ));
        let (expanded, expanded_x) = input(TOKENS * SELECTED);
        let down = read(CubeBackend::gguf_typed_routed_matmul(
            expanded, gate, ids_gpu, format, ROWS, COLS, EXPERTS, true, precision,
        ));
        for (route, id) in ids.into_iter().enumerate() {
            for row in 0..ROWS {
                let i = route * ROWS + row;
                if !(0..EXPERTS as i32).contains(&id) {
                    assert!(fused[i].is_nan() && down[i].is_nan());
                    continue;
                }
                let w = id as usize * ROWS + row;
                let g = dot(&x, &gate_weights, route / SELECTED, w);
                let u = dot(&x, &up_weights, route / SELECTED, w);
                close(fused[i], g / (1.0 + (-g).exp()) * u);
                close(down[i], dot(&expanded_x, &gate_weights, route, w));
            }
        }
    }
}
