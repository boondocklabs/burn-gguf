use burn::tensor::{DType, Shape};
use burn_cubecl::tensor::CubeTensor;
use cubecl::{CubeDim, client::Client};
use half::f16;

use super::{PackedMatmulPrecision, THREADS, grid};
use crate::{
    kernel::{
        self, DenseActivations, TENSOR_CORE_ROWS, TENSOR_CORE_TOKENS, TensorCoreConfig,
        WeightStaging,
    },
    quantized_format::{PackedTensor, QuantFormat},
};

const WARPS: usize = 4;
pub(super) const ROUTES_PER_GROUP: usize = WARPS * TENSOR_CORE_TOKENS;
const K_TILES_PER_STAGE: usize = 16;
const DECODE_K_TILES_PER_STAGE: usize = 4;

fn config() -> TensorCoreConfig {
    TensorCoreConfig::new(WeightStaging::BlockShared, WARPS)
        .with_k_tiles_per_stage(K_TILES_PER_STAGE)
}

pub(in crate::packed) fn supports(client: &Client) -> bool {
    kernel::supports_shared_matmul_tensor_core::<f16>(client)
        && 2 * config().shared_weight_bytes() <= client.properties().hardware.max_shared_memory_size
}

fn partials(out: &CubeTensor, parts: usize) -> CubeTensor {
    let elements = out.meta.num_elements();
    CubeTensor::new_contiguous(
        out.client.clone(),
        out.device.clone(),
        Shape::new([parts, elements]),
        out.client.empty(parts * elements * 4),
        DType::F32,
    )
}

fn reduce(partial: CubeTensor, out: &CubeTensor, parts: usize) {
    unsafe {
        kernel::reduce_tensor_core_split_k::launch_unchecked(
            &out.client,
            grid(out.meta.num_elements().div_ceil(THREADS)),
            CubeDim::new_1d(THREADS as u32),
            partial.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            parts,
        );
    }
}

pub(super) fn matmul<Q: QuantFormat>(
    input: &CubeTensor,
    packed: &CubeTensor,
    out: &CubeTensor,
    rows: usize,
    columns: usize,
) {
    let config = config();
    let tokens = input.meta.shape()[0];
    let blocks = rows.div_ceil(TENSOR_CORE_ROWS) * tokens.div_ceil(WARPS * TENSOR_CORE_TOKENS);
    let sms = out
        .client
        .properties()
        .hardware
        .num_streaming_multiprocessors
        .unwrap_or(0) as usize;
    let parts = (3 * sms)
        .div_ceil(blocks)
        .next_power_of_two()
        .min(columns.div_ceil(config.k_columns_per_stage()));
    let input = input.clone().into_tensor_arg();
    let packed = PackedTensor::<Q>::from_bindings(packed.clone().into_tensor_arg(), None);
    unsafe {
        if parts > 1 {
            let partial = partials(out, parts);
            let (grid, block) = config.split_k_launch_dims(rows, tokens, columns, parts);
            kernel::matmul_tensor_core_split_k::launch_unchecked::<Q, f16, DenseActivations<f32>>(
                &out.client,
                grid,
                block,
                input.into(),
                packed,
                partial.clone().into_tensor_arg(),
                rows,
                columns,
                config,
                parts,
            );
            reduce(partial, out, parts);
        } else {
            let (grid, block) = config.launch_dims(rows, tokens);
            kernel::matmul_tensor_core::launch_unchecked::<Q, f16, DenseActivations<f32>>(
                &out.client,
                grid,
                block,
                input.into(),
                packed,
                out.clone().into_tensor_arg(),
                rows,
                columns,
                config,
            );
        }
    }
}

#[derive(Clone)]
pub(in crate::packed) struct ExpertSchedule {
    pub(super) entries: CubeTensor,
    pub(super) groups: usize,
    pub(super) routes_per_group: usize,
}

pub(in crate::packed) fn prepare_routes(
    ids: &CubeTensor,
    experts: usize,
    precision: PackedMatmulPrecision,
) -> Option<ExpertSchedule> {
    let routes = ids.meta.num_elements();
    if ids.meta.shape()[0] <= 1 || routes == 0 || routes > (i32::MAX as usize - 1) / 4 {
        return None;
    }
    // On Ada the 256-expert, top-8 layout benefits from two token tiles
    // even at 512 tokens (16 routes per expert). Hot experts can still
    // span multiple groups without changing the route permutation.
    let compact_limit = if experts == 256
        && ids.meta.shape()[1] == 8
        && ids.client.properties().identity.fingerprint == "ptx_sm89"
    {
        2 * TENSOR_CORE_TOKENS
    } else {
        TENSOR_CORE_TOKENS
    };
    let routes_per_group = if precision == PackedMatmulPrecision::Q8
        && ids.meta.shape()[0] >= super::int8_matmul::LONG_PREFILL_TOKENS
        && routes <= experts.saturating_mul(compact_limit)
        && crate::target::Target::cube(&ids.device) == crate::target::Target::Cuda
    {
        2 * TENSOR_CORE_TOKENS
    } else {
        ROUTES_PER_GROUP
    };
    let groups = kernel::expert_route_groups(routes, experts, routes_per_group);
    let scratch = |len| {
        CubeTensor::new_contiguous(
            ids.client.clone(),
            ids.device.clone(),
            Shape::new([len]),
            ids.client.empty(len * 4),
            DType::I32,
        )
    };
    let entries = scratch(1 + 3 * groups + routes);
    unsafe {
        if let Some(threads) =
            kernel::expert_routes::parallel_grouping_threads(&ids.client, experts, routes)
        {
            kernel::expert_routes::group_routes_parallel::launch_unchecked(
                &ids.client,
                cubecl::CubeCount::new_single(),
                CubeDim::new_1d(threads),
                ids.clone().into_tensor_arg(),
                entries.clone().into_tensor_arg(),
                experts,
                routes_per_group,
                ids.client.properties().hardware.plane_size_min as usize,
            );
        } else {
            kernel::group_expert_routes::launch_unchecked(
                &ids.client,
                cubecl::CubeCount::new_single(),
                CubeDim::new_1d(1),
                ids.clone().into_tensor_arg(),
                scratch(experts + 1).into_tensor_arg(),
                entries.clone().into_tensor_arg(),
                experts,
                routes_per_group,
            );
        }
    }
    Some(ExpertSchedule {
        entries,
        groups,
        routes_per_group,
    })
}

pub(super) fn routed<Q: QuantFormat>(
    input: &CubeTensor,
    packed: &CubeTensor,
    up: Option<&CubeTensor>,
    ids: &CubeTensor,
    out: &CubeTensor,
    rows: usize,
    columns: usize,
    experts: usize,
    expanded: bool,
    schedule: Option<&ExpertSchedule>,
) {
    let tokens = ids.meta.shape()[0];
    let mut config = if tokens == 1 {
        config().with_k_tiles_per_stage(DECODE_K_TILES_PER_STAGE)
    } else {
        config()
    };
    let selected = ids.meta.shape()[1];
    let stages = columns.div_ceil(config.k_columns_per_stage());
    let schedule = schedule
        .cloned()
        .or_else(|| prepare_routes(ids, experts, PackedMatmulPrecision::F16));
    let grouped = schedule.is_some();
    // Even if all routes selected a single expert, each token group still
    // exposes a full grid of independent output row tiles.
    let groups_at_least = if grouped {
        ids.meta.num_elements().div_ceil(ROUTES_PER_GROUP)
    } else {
        ids.meta.num_elements()
    };
    let output_tiles = rows.div_ceil(TENSOR_CORE_ROWS) * groups_at_least;
    let sms = out
        .client
        .properties()
        .hardware
        .num_streaming_multiprocessors
        .unwrap_or(0) as usize;
    let target_parts = if tokens == 1 {
        4
    } else {
        (2 * sms).div_ceil(output_tiles.max(1)).max(1)
    };
    let parts = stages.min(target_parts);
    let (routes, groups) = match schedule {
        Some(schedule) => (schedule.entries, schedule.groups),
        None => (ids.clone(), ids.meta.num_elements()),
    };
    let fused = up.is_some();
    if fused && parts == 1 {
        config = config.with_fused_swiglu();
    }
    let (grid_count, block) = config.routed_launch_dims(rows, groups, columns, parts);
    let destination = if parts > 1 {
        partials(out, if fused { parts * 2 } else { parts })
    } else {
        out.clone()
    };
    unsafe {
        kernel::routed_tensor_core::launch_unchecked::<Q, Q, f16, DenseActivations<f32>>(
            &out.client,
            grid_count,
            block,
            input.clone().into_tensor_arg().into(),
            PackedTensor::<Q>::from_bindings(packed.clone().into_tensor_arg(), None),
            up.map(|weight| {
                PackedTensor::<Q>::from_bindings(weight.clone().into_tensor_arg(), None)
            })
            .into(),
            routes.into_tensor_arg(),
            destination.clone().into_tensor_arg(),
            grouped,
            rows,
            columns,
            experts,
            selected,
            expanded,
            config,
            parts,
        );
    }
    if fused && parts > 1 {
        unsafe {
            kernel::reduce_tensor_core_swiglu::launch_unchecked(
                &out.client,
                grid(out.meta.num_elements().div_ceil(THREADS)),
                CubeDim::new_1d(THREADS as u32),
                destination.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                parts,
            );
        }
    } else if parts > 1 {
        reduce(destination, out, parts);
    }
}
