use super::*;
use crate::{
    loader::{
        decode_tensor,
        tests::{new_quant_fixture, quant_fixture},
    },
    quantized_format::gguf::{GGMLType, Q4_K, Q6_K},
};
use burn::tensor::{DType, Shape};
use burn_cubecl::tensor::CubeTensor;

#[test]
#[ignore = "requires CubeCL"]
fn parallel_expert_groups_cover_sparse_routes() {
    const EXPERTS: usize = 128;
    const ROUTES_PER_GROUP: usize = 32;
    let device = capabilities::test_device();
    let client = device.client();
    let tensor = |values: &[i32]| {
        let bytes = values
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>();
        CubeTensor::new_contiguous(
            client.clone(),
            device.clone(),
            Shape::new([values.len()]),
            client.create_from_slice(&bytes),
            DType::I32,
        )
    };
    for dominant_routes in [35usize, 2051] {
        let mut ids = vec![0i32; dominant_routes];
        ids.extend([127, -1, 127]);
        let Some(threads) = expert_routes::parallel_grouping_threads(&client, EXPERTS, ids.len())
        else {
            return;
        };
        let entries = 1 + 3 * expert_route_groups(ids.len(), EXPERTS, ROUTES_PER_GROUP) + ids.len();
        let schedule = tensor(&vec![-1; entries]);
        unsafe {
            expert_routes::group_routes_parallel::launch_unchecked(
                &client,
                CubeCount::new_single(),
                CubeDim::new_1d(threads),
                tensor(&ids).into_tensor_arg(),
                schedule.clone().into_tensor_arg(),
                EXPERTS,
                ROUTES_PER_GROUP,
                client.properties().hardware.plane_size_min as usize,
            );
        }
        let result = client
            .read_one(schedule.handle)
            .unwrap()
            .chunks_exact(4)
            .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        let groups = dominant_routes.div_ceil(ROUTES_PER_GROUP);
        let dominant = dominant_routes as i32;
        assert_eq!(result[0], (groups + 2) as i32);
        for (group, first) in (0..dominant_routes).step_by(ROUTES_PER_GROUP).enumerate() {
            let at = 1 + 3 * group;
            let count = (dominant_routes - first).min(ROUTES_PER_GROUP);
            assert_eq!(&result[at..at + 3], &[0, first as i32, count as i32]);
        }
        let at = 1 + 3 * groups;
        assert_eq!(
            &result[at..at + 6],
            &[127, dominant, 2, 128, dominant + 2, 1]
        );
        let (first, last) = result[entries - ids.len()..].split_at(dominant_routes);
        assert_eq!(
            first
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>(),
            (0..dominant).collect()
        );
        assert_eq!(
            last.iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>(),
            [dominant, dominant + 1, dominant + 2].into()
        );
        assert_eq!(last[2], dominant + 1);
    }
}

#[test]
#[ignore = "requires CubeCL"]
fn expert_output_reduction_matches_burn() {
    use burn::tensor::{Device, Tensor, TensorData};

    const SELECTED: usize = 8;
    const ROWS: usize = 2048;
    let device = Device::default();
    for tokens in [1, 8, 32, 64] {
        // Binary fractions give exact products and sums in every reduction order.
        // For other inputs check both reductions against an independent FP64 dot.
        for (denom, weight_denom) in [(128.0, 128.0), (107.0, 79.0)] {
            let data = (0..tokens * SELECTED * ROWS)
                .map(|i| ((i * 43 % 173) as f32 - 86.0) / denom)
                .collect::<Vec<_>>();
            let weights = (0..tokens * SELECTED)
                .map(|i| (i * 19 % 71) as f32 / weight_denom)
                .collect::<Vec<_>>();
            let x = Tensor::<3>::from_data(
                TensorData::new(data.clone(), [tokens, SELECTED, ROWS]),
                &device,
            );
            let w = Tensor::<2>::from_data(
                TensorData::new(weights.clone(), [tokens, SELECTED]),
                &device,
            );
            let burn = (x.clone() * w.clone().unsqueeze_dim::<3>(2))
                .sum_dim(1)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let actual = combine_expert_outputs(x, w, false)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_eq!(actual.len(), tokens * ROWS);
            assert_eq!(burn.len(), actual.len());
            for (i, (a, b)) in actual.into_iter().zip(burn).enumerate() {
                let first = i / ROWS * SELECTED;
                let mut reference = 0.0;
                let mut norm = 0.0;
                for j in first..first + SELECTED {
                    let term = f64::from(data[j * ROWS + i % ROWS]) * f64::from(weights[j]);
                    reference += term;
                    norm += term.abs();
                }
                // At most SELECTED rounded operations along a dot product path.
                let u = SELECTED as f64 * f64::from(f32::EPSILON) / 2.0;
                let bound = if denom == 128.0 {
                    0.0
                } else {
                    u / (1.0 - u) * norm
                };
                for value in [a, b] {
                    assert!(
                        (f64::from(value) - reference).abs() <= bound,
                        "expert reduction at {i} with {tokens} tokens: {value} vs {reference} (bound {bound})"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires CubeCL"]
fn packed_gather_and_routed_kernels_match_cpu() {
    const TOKENS: usize = 22;
    const SELECTED: usize = 2;
    const EXPERTS: usize = 3;
    const ROWS: usize = 5;
    const COLS: usize = 256;
    let device = capabilities::test_device();
    let client = device.client();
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
    let mut q4 = quant_fixture(4).0.repeat((EXPERTS * ROWS).div_ceil(3));
    q4.truncate(EXPERTS * ROWS * 144);
    let mut q6 = new_quant_fixture(14, 210);
    q6.truncate(EXPERTS * ROWS * 210);
    for (i, block) in q4.chunks_exact_mut(144).enumerate() {
        block[..2].copy_from_slice(&half::f16::from_f32((i + 1) as f32 / 2048.0).to_le_bytes());
        block[2..4].copy_from_slice(&half::f16::from_f32(0.015625).to_le_bytes());
    }
    for (i, block) in q6.chunks_exact_mut(210).enumerate() {
        block[208..210]
            .copy_from_slice(&half::f16::from_f32((i + 1) as f32 / 8192.0).to_le_bytes());
    }
    let decode = |bytes: &[u8], kind| {
        decode_tensor(bytes, Shape::new([EXPERTS, ROWS, COLS]), kind)
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap()
    };
    let q4_cpu = decode(&q4, GGMLType::Q4_K);
    let q6_cpu = decode(&q6, GGMLType::Q6_K);
    let q4 = tensor(Shape::new([q4.len()]), DType::U8, &q4);
    let q6 = tensor(Shape::new([q6.len()]), DType::U8, &q6);
    let bind_q4 = || PackedTensor::<Q4_K>::from_bindings(q4.clone().into_tensor_arg(), None);
    let bind_q6 = || PackedTensor::<Q6_K>::from_bindings(q6.clone().into_tensor_arg(), None);
    let mut ids = [2i32; TOKENS * SELECTED];
    ids[..5].copy_from_slice(&[2, 0, -1, 1, 3]);
    let id_bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    let ids_gpu = tensor(Shape::new([TOKENS, SELECTED]), DType::I32, &id_bytes);
    let sentinel = f32::INFINITY.to_le_bytes();

    let embeddings = tensor(
        Shape::new([TOKENS, SELECTED, COLS]),
        DType::F32,
        &sentinel.repeat(ids.len() * COLS),
    );
    embedding::launch::<Q6_K>(
        &client,
        CubeCount::Static(2, (ids.len() * COLS).div_ceil(256) as u32, 1),
        CubeDim::new_1d(128),
        ids_gpu.clone().into_tensor_arg(),
        bind_q6(),
        embeddings.clone().into_tensor_arg(),
        EXPERTS,
        COLS,
    );
    for (values, id) in read(embeddings).chunks_exact(COLS).zip(ids) {
        if (0..EXPERTS as i32).contains(&id) {
            let start = id as usize * COLS;
            assert_eq!(values, &q6_cpu[start..start + COLS]);
        } else {
            assert!(values.iter().all(|v| v.is_nan()));
        }
    }

    let activations: Vec<_> = (0..ids.len() * COLS)
        .map(|i| ((i * 29 % 127) as f32 - 63.0) / 64.0)
        .collect();
    let input = |count| {
        let bytes: Vec<_> = activations[..count * COLS]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        tensor(Shape::new([count, COLS]), DType::F32, &bytes)
    };
    let shared = input(TOKENS);
    let expanded = input(TOKENS * SELECTED);
    let new_output = || {
        tensor(
            Shape::new([TOKENS, SELECTED, ROWS]),
            DType::F32,
            &sentinel.repeat(ids.len() * ROWS),
        )
    };
    let verify = |gate: Vec<f32>, down: Vec<f32>, fused: Vec<f32>, round: fn(f32) -> f32| {
        for (route, id) in ids.into_iter().enumerate() {
            for row in 0..ROWS {
                let i = route * ROWS + row;
                if !(0..EXPERTS as i32).contains(&id) {
                    assert!(gate[i].is_nan() && down[i].is_nan() && fused[i].is_nan());
                    continue;
                }
                let weight = (id as usize * ROWS + row) * COLS;
                let dot = |token, weights: &[f32]| {
                    activations[token * COLS..(token + 1) * COLS]
                        .iter()
                        .zip(&weights[weight..weight + COLS])
                        .map(|(&x, &w)| f64::from(round(x)) * f64::from(round(w)))
                        .sum::<f64>()
                };
                let gate_cpu = dot(route / SELECTED, &q4_cpu);
                let up_cpu = dot(route / SELECTED, &q6_cpu);
                let expected = [
                    gate_cpu,
                    dot(route, &q6_cpu),
                    gate_cpu / (1.0 + (-gate_cpu).exp()) * up_cpu,
                ];
                for (actual, expected) in [gate[i], down[i], fused[i]].into_iter().zip(expected) {
                    assert!(
                        (f64::from(actual) - expected).abs() < 1e-4 * (1.0 + expected.abs()),
                        "route {route} row {row}: expected {expected}, got {actual}"
                    );
                }
            }
        }
    };
    for tile in [1usize, 2, 4] {
        let plane = capabilities::fixed_plane(&client).unwrap();
        let blocks = (ids.len() * ROWS.div_ceil(tile)).div_ceil(128 / plane);
        let grid = CubeCount::Static(2, blocks.div_ceil(2) as u32, 1);
        let block = CubeDim::new_1d(128);
        let gate = new_output();
        let down = new_output();
        let fused = new_output();
        routed_matmul::launch::<Q4_K, DenseActivations<f32>>(
            &client,
            grid.clone(),
            block,
            shared.clone().into_tensor_arg().into(),
            bind_q4(),
            ids_gpu.clone().into_tensor_arg(),
            gate.clone().into_tensor_arg(),
            ROWS,
            COLS,
            EXPERTS,
            SELECTED,
            false,
            tile,
        );
        routed_matmul::launch::<Q6_K, DenseActivations<f32>>(
            &client,
            grid.clone(),
            block,
            expanded.clone().into_tensor_arg().into(),
            bind_q6(),
            ids_gpu.clone().into_tensor_arg(),
            down.clone().into_tensor_arg(),
            ROWS,
            COLS,
            EXPERTS,
            SELECTED,
            true,
            tile,
        );
        routed_swiglu::launch::<Q4_K, Q6_K, DenseActivations<f32>>(
            &client,
            grid,
            block,
            shared.clone().into_tensor_arg().into(),
            bind_q4(),
            bind_q6(),
            ids_gpu.clone().into_tensor_arg(),
            fused.clone().into_tensor_arg(),
            ROWS,
            COLS,
            EXPERTS,
            SELECTED,
            tile,
        );
        verify(read(gate), read(down), read(fused), |x| x);
    }

    if supports_shared_matmul_tensor_core::<half::f16>(&client) {
        let mut codes = Vec::with_capacity(TOKENS * COLS);
        let mut scales = Vec::with_capacity(TOKENS * COLS / 32 * 4);
        for (block, values) in activations[..TOKENS * COLS].chunks_exact(32).enumerate() {
            let scale = if block % 2 == 0 {
                1.0f32 / 64.0
            } else {
                1.0 / 128.0
            };
            codes.extend(values.iter().map(|v| (v / scale) as i8 as u8));
            scales.extend(scale.to_le_bytes());
        }
        let codes = tensor(Shape::new([TOKENS, COLS]), DType::I8, &codes);
        let scales = tensor(Shape::new([TOKENS * COLS / 32]), DType::F32, &scales);
        let config = TensorCoreConfig::new(WeightStaging::BlockShared, 4).with_k_tiles_per_stage(4);
        let parts = 3;
        let routes_per_group = 4 * TENSOR_CORE_TOKENS;
        let groups = expert_route_groups(ids.len(), EXPERTS, routes_per_group);
        let entries = 1 + 3 * groups + ids.len();
        let schedule = tensor(Shape::new([entries]), DType::I32, &vec![0; entries * 4]);
        let cursors = tensor(
            Shape::new([EXPERTS + 1]),
            DType::I32,
            &[0; (EXPERTS + 1) * 4],
        );
        group_expert_routes::launch(
            &client,
            CubeCount::new_single(),
            CubeDim::new_1d(1),
            ids_gpu.clone().into_tensor_arg(),
            cursors.into_tensor_arg(),
            schedule.clone().into_tensor_arg(),
            EXPERTS,
            routes_per_group,
        );

        let parallel =
            expert_routes::parallel_grouping_threads(&client, EXPERTS, ids.len()).map(|threads| {
                let schedule = tensor(Shape::new([entries]), DType::I32, &vec![0; entries * 4]);
                unsafe {
                    expert_routes::group_routes_parallel::launch_unchecked(
                        &client,
                        CubeCount::new_single(),
                        CubeDim::new_1d(threads),
                        ids_gpu.clone().into_tensor_arg(),
                        schedule.clone().into_tensor_arg(),
                        EXPERTS,
                        routes_per_group,
                        client.properties().hardware.plane_size_min as usize,
                    );
                }
                schedule
            });
        let schedules = [(false, &ids_gpu, ids.len()), (true, &schedule, groups)];
        for (grouped, routes, groups) in schedules
            .into_iter()
            .chain(parallel.as_ref().map(|schedule| (true, schedule, groups)))
        {
            let (grid, block) = config.routed_launch_dims(ROWS, groups, COLS, parts);
            let partial = |projections| {
                tensor(
                    Shape::new([projections * parts, TOKENS, SELECTED, ROWS]),
                    DType::F32,
                    &sentinel.repeat(projections * parts * ids.len() * ROWS),
                )
            };
            let (gate_parts, down_parts, fused_parts) = (partial(1), partial(1), partial(2));
            routed_tensor_core::launch::<Q4_K, Q6_K, half::f16, DenseActivations<f32>>(
                &client,
                grid.clone(),
                block,
                shared.clone().into_tensor_arg().into(),
                bind_q4(),
                None.into(),
                routes.clone().into_tensor_arg(),
                gate_parts.clone().into_tensor_arg(),
                grouped,
                ROWS,
                COLS,
                EXPERTS,
                SELECTED,
                false,
                config,
                parts,
            );
            routed_tensor_core::launch::<Q6_K, Q6_K, half::f16, DenseActivations<f32>>(
                &client,
                grid.clone(),
                block,
                expanded.clone().into_tensor_arg().into(),
                bind_q6(),
                None.into(),
                routes.clone().into_tensor_arg(),
                down_parts.clone().into_tensor_arg(),
                grouped,
                ROWS,
                COLS,
                EXPERTS,
                SELECTED,
                true,
                config,
                parts,
            );
            routed_tensor_core::launch::<Q4_K, Q6_K, half::f16, Q8Activations>(
                &client,
                grid,
                block,
                Q8Activations::from_bindings(
                    codes.clone().into_tensor_arg(),
                    scales.clone().into_tensor_arg(),
                ),
                bind_q4(),
                Some(bind_q6()).into(),
                routes.clone().into_tensor_arg(),
                fused_parts.clone().into_tensor_arg(),
                grouped,
                ROWS,
                COLS,
                EXPERTS,
                SELECTED,
                false,
                config,
                parts,
            );
            let (gate, down, fused) = (new_output(), new_output(), new_output());
            let reduce_grid = CubeCount::Static((ids.len() * ROWS).div_ceil(128) as u32, 1, 1);
            for (src, dst) in [(gate_parts, &gate), (down_parts, &down)] {
                reduce_tensor_core_split_k::launch(
                    &client,
                    reduce_grid.clone(),
                    block,
                    src.into_tensor_arg(),
                    dst.clone().into_tensor_arg(),
                    parts,
                );
            }
            reduce_tensor_core_swiglu::launch(
                &client,
                reduce_grid,
                block,
                fused_parts.into_tensor_arg(),
                fused.clone().into_tensor_arg(),
                parts,
            );
            verify(read(gate), read(down), read(fused), |x| {
                half::f16::from_f32(x).to_f32()
            });
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn dspark_expert_reduction_matches_serial_cuda() {
    use burn::tensor::{Device, Tensor, TensorData};
    let device = Device::cuda(0);
    let x = Tensor::<3>::from_data(
        TensorData::new(
            (0..8 * 8 * 2048)
                .map(|i| ((i * 43 % 173) as f32 - 86.) / 107.)
                .collect::<Vec<_>>(),
            [8, 8, 2048],
        ),
        &device,
    );
    let w = Tensor::<2>::from_data(
        TensorData::new(
            (0..64)
                .map(|i| (i * 19 % 71) as f32 / 79.)
                .collect::<Vec<_>>(),
            [8, 8],
        ),
        &device,
    );
    let run = |range: std::ops::Range<usize>| {
        combine_expert_outputs(
            x.clone().slice([range.clone(), 0..8, 0..2048]),
            w.clone().slice([range, 0..8]),
            true,
        )
    };
    for width in [2, 4, 8] {
        let serial = Tensor::cat((0..width).map(|i| run(i..i + 1)).collect(), 0);
        assert_eq!(
            run(0..width).into_data().as_bytes(),
            serial.into_data().as_bytes()
        );
    }
}
