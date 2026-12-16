use cubecl::{
    client::Client,
    ir::{
        ElemType, IntKind, Type,
        features::{AtomicUsage, Plane},
    },
    prelude::*,
};

pub(crate) fn parallel_grouping_threads(
    client: &Client,
    experts: usize,
    routes: usize,
) -> Option<u32> {
    const SMALL_CUBE: u32 = 128;
    const LARGE_CUBE: u32 = 512;
    const LARGE_BATCH: usize = 1024;
    let properties = client.properties();
    let hardware = &properties.hardware;
    let atomics = properties.shared_atomic_type_usage(Type::atomic(ElemType::Int(IntKind::I32)));
    let plane = hardware.plane_size_min;
    let max_threads = hardware.max_units_per_cube.min(hardware.max_cube_dim.0);
    let supported = plane == hardware.plane_size_max
        && plane > 0
        && properties.features.plane.contains(Plane::Ops)
        && (experts + 1) * 4 <= hardware.max_shared_memory_size
        && atomics.contains(AtomicUsage::LoadStore)
        && atomics.contains(AtomicUsage::Add);
    if !supported {
        return None;
    }
    let threads =
        if routes >= LARGE_BATCH && max_threads >= LARGE_CUBE && LARGE_CUBE.is_multiple_of(plane) {
            LARGE_CUBE
        } else {
            SMALL_CUBE
        };
    (max_threads >= threads && threads.is_multiple_of(plane)).then_some(threads)
}

/// Upper bound on the number of workgroups of routes, including an invalid-ID bin.
pub fn expert_route_groups(routes: usize, experts: usize, routes_per_group: usize) -> usize {
    routes.min(experts + routes.div_ceil(routes_per_group))
}

/// Build a compact GPU schedule with a group count, triples of
/// (expert, first route, route count), and an original-route permutation at the end.
/// Launch one thread. Cursors hold one entry per expert plus the invalid-ID bin.
#[cube(launch, launch_unchecked)]
pub fn group_expert_routes(
    ids: &Tensor<i32>,
    cursors: &mut Tensor<i32>,
    schedule: &mut Tensor<i32>,
    #[comptime] experts: usize,
    #[comptime] routes_per_group: usize,
) {
    let routes = ids.len();
    let order_base = schedule.len() - routes;
    for expert in 0..experts + 1 {
        cursors[expert] = 0i32;
    }
    for route in 0..routes {
        let expert = expert_bin(ids[route], experts);
        cursors[expert] += 1i32;
    }

    let mut position = 0usize;
    let mut group = 0usize;
    for expert in 0..experts + 1 {
        let count = usize::cast_from(cursors[expert]);
        cursors[expert] = i32::cast_from(position);
        let mut offset = 0usize;
        while offset < count {
            let base = 1 + group * 3;
            schedule[base] = i32::cast_from(expert);
            schedule[base + 1] = i32::cast_from(position + offset);
            schedule[base + 2] = i32::cast_from((count - offset).min(routes_per_group));
            offset += routes_per_group;
            group += 1;
        }
        position += count;
    }
    schedule[0] = i32::cast_from(group);
    for route in 0..routes {
        let expert = expert_bin(ids[route], experts);
        let position = usize::cast_from(cursors[expert]);
        schedule[order_base + position] = i32::cast_from(route);
        cursors[expert] += 1i32;
    }
}

#[cube]
fn expert_bin(id: i32, #[comptime] experts: usize) -> usize {
    let mut expert = usize::cast_from(id);
    if id < 0 || expert >= experts {
        expert = experts;
    }
    expert
}

/// Group routes with a workgroup-local histogram and cursors. Each entry in
/// the permutation still identifies its original output row.
#[cube(launch_unchecked)]
pub(crate) fn group_routes_parallel(
    ids: &Tensor<i32>,
    schedule: &mut Tensor<i32>,
    #[comptime] experts: usize,
    #[comptime] routes_per_group: usize,
    #[comptime] plane_size: usize,
) {
    let thread = UNIT_POS_X as usize;
    let step = CUBE_DIM as usize;
    let routes = ids.len();
    let order_base = schedule.len() - routes;
    let cursors = Shared::<[Atomic<i32>]>::new_slice(comptime!(experts + 1));
    for e in range_stepped(thread, experts + 1, step) {
        cursors[e].store(0i32);
    }
    sync_cube();
    for route in range_stepped(thread, routes, step) {
        cursors[expert_bin(ids[route], experts)].fetch_add(1i32);
    }
    sync_cube();
    if PLANE_POS == 0 {
        // Keep every lane active through the scans, including those whose
        // assigned range extends past the final bin.
        let bins_per_lane = comptime!((experts + 1).div_ceil(plane_size));
        let first_expert = UNIT_POS_PLANE as usize * bins_per_lane;
        let mut counts = Array::<usize>::new(bins_per_lane);
        let mut route_count = 0usize;
        let mut group_count = 0usize;
        #[unroll]
        for bin in 0usize..bins_per_lane {
            let expert = first_expert + bin;
            let count = usize::cast_from(cursors[usize::min(expert, experts)].load());
            let count = select(expert <= experts, count, 0usize);
            counts[bin] = count;
            route_count += count;
            group_count += count.div_ceil(routes_per_group);
        }
        let route_end = usize::cast_from(plane_inclusive_sum(i32::cast_from(route_count)));
        let group_end = usize::cast_from(plane_inclusive_sum(i32::cast_from(group_count)));
        let mut position = route_end - route_count;
        let mut group = group_end - group_count;
        if UNIT_POS_PLANE as usize == plane_size - 1 {
            schedule[0] = i32::cast_from(group_end);
        }
        let bins = usize::min(first_expert + bins_per_lane, experts + 1)
            - usize::min(first_expert, experts + 1);
        for bin in 0usize..bins {
            let expert = first_expert + bin;
            let count = counts[bin];
            cursors[expert].store(i32::cast_from(position));
            for offset in range_stepped(0usize, count, routes_per_group) {
                let base = 1 + group * 3;
                schedule[base] = i32::cast_from(expert);
                schedule[base + 1] = i32::cast_from(position + offset);
                schedule[base + 2] = i32::cast_from((count - offset).min(routes_per_group));
                group += 1;
            }
            position += count;
        }
    }
    sync_cube();
    for route in range_stepped(thread, routes, step) {
        let expert = expert_bin(ids[route], experts);
        let position = usize::cast_from(cursors[expert].fetch_add(1i32));
        schedule[order_base + position] = i32::cast_from(route);
    }
}
