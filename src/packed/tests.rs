use super::*;
use crate::loader::{
    decode_tensor,
    tests::{f32_bytes, new_quant_fixture, quant_fixture},
};

#[test]
#[ignore = "requires a CubeCL device"]
fn typed_prefill_matches_decoded_weights_on_partial_tiles() {
    const ROWS: usize = 32;
    const COLS: usize = 256;
    let device = Device::default();
    for (format, size, blocks) in [(8, 34, 8), (12, 144, 1), (13, 176, 1)] {
        // Binary fractions keep both operands exactly representable in FP16.
        let mut raw = new_quant_fixture(format, size);
        raw.truncate(ROWS * blocks * size);
        for block in raw.chunks_exact_mut(size) {
            block[..2].copy_from_slice(&half::f16::from_f32(1.0 / 256.0).to_le_bytes());
            if format != 8 {
                block[2..4].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes());
            }
        }
        let shape = Shape::new([ROWS, COLS]);
        let reference = floats(
            decode_tensor(
                &raw,
                shape.clone(),
                gguf_rs::GGMLType::try_from(format).unwrap(),
            )
            .unwrap(),
        );
        let weight = PackedWeight::from_gguf(&raw, shape, format, &device)
            .unwrap()
            .with_typed_kernels(TensorCoreMode::Prefill);
        // Prefill mode also dispatches single-token FP32 matvecs during decode.
        for tokens in [1, 17, 65] {
            let values = (0..tokens * COLS)
                .map(|i| ((i * 13 % 31) as f32 - 15.0) / 16.0)
                .collect::<Vec<_>>();
            let input =
                Tensor::<2>::from_data(TensorData::new(values.clone(), [tokens, COLS]), &device);
            let output = weight.matmul(input, 0);
            assert_eq!(output.dims(), [tokens, ROWS]);
            let actual = floats(output.into_data());
            for (i, &value) in actual.iter().enumerate() {
                let x = &values[i / ROWS * COLS..];
                let w = &reference[i % ROWS * COLS..][..COLS];
                let expected = x.iter().zip(w).map(|(a, b)| a * b).sum::<f32>();
                assert!(
                    (value - expected).abs() < 0.001,
                    "format {format}, index {i}: {value} != {expected}"
                );
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn dspark_projections_match_individual_decode_rows_cuda() {
    let device = Device::cuda(0);
    let cols = 2048;
    let rows = 32;
    for batch in [2, 3, 4, 5, 7, 8] {
        let input = Tensor::<2>::from_data(
            TensorData::new(
                (0..batch * cols)
                    .map(|i| ((i * 43 % 173) as f32 - 86.) / 107.)
                    .collect::<Vec<_>>(),
                [batch, cols],
            ),
            &device,
        );
        for (format, size, block) in [
            (0, 4, 1),
            (8, 34, 32),
            (12, 144, 256),
            (14, 210, 256),
            (30, 2, 1),
        ] {
            let len = rows * cols / block * size;
            let raw = if format == 30 {
                (0..rows * cols)
                    .flat_map(|i| {
                        half::bf16::from_f32(((i * 53 % 139) as f32 - 69.) / 71.).to_le_bytes()
                    })
                    .collect::<Vec<_>>()
            } else if format == 0 {
                (0..rows * cols)
                    .flat_map(|i| (((i * 53 % 139) as f32 - 69.) / 71.).to_le_bytes())
                    .collect::<Vec<_>>()
            } else {
                let fixture = new_quant_fixture(format, size);
                let mut raw = fixture.repeat(len.div_ceil(fixture.len()));
                raw.truncate(len);
                if format == 12 {
                    for block in raw.chunks_exact_mut(size) {
                        block[2..4].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes());
                    }
                }
                raw
            };
            let mut weight =
                PackedWeight::from_gguf(&raw, Shape::new([rows, cols]), format, &device)
                    .unwrap()
                    .with_typed_kernels(TensorCoreMode::QuantizedPrefill);
            let single = (0..batch)
                .map(|i| weight.matmul(input.clone().slice([i..i + 1, 0..cols]), 0))
                .collect();
            let expected = Tensor::cat(single, 0).into_data();
            if format == 30 {
                // BF16 is a draft projection, independent of target eligibility.
                weight = weight.with_typed_kernels(TensorCoreMode::Off);
            } else {
                weight.use_decode_matvec().unwrap();
            }
            let actual = weight.matmul(input.clone(), 0).into_data();
            assert_eq!(
                actual.as_bytes(),
                expected.as_bytes(),
                "format {format}, batch {batch}"
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn dspark_grouped_qkv_matches_separate_projections_cuda() {
    let device = Device::cuda(0);
    let cols = 512usize;
    let project = |rows: usize, format: u32, aligned: bool| {
        let size = if format == 12 { 144 } else { 210 };
        let shape = Shape::new([rows, cols]);
        let mut bytes = new_quant_fixture(format, size);
        bytes.truncate(rows * 2 * size);
        for block in bytes.chunks_exact_mut(size) {
            let offset = if format == 12 { 0 } else { 208 };
            block[offset..offset + 2].copy_from_slice(&half::f16::from_f32(0.001).to_le_bytes());
            if format == 12 {
                block[2..4].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
            }
        }
        let n = bytes.len();
        let desc = WeightDesc::new(n, &shape, format).unwrap();
        let mut p = PackedLinear::new(cols, rows);
        p.load(
            PackedWeight::from_mapping(&bytes.into(), 0..n, desc, &device, aligned)
                .unwrap()
                .with_typed_kernels(TensorCoreMode::Off),
        );
        p
    };
    // The matrices start on different planes inside a workgroup. The
    // final group also contains a plane beyond the end of the value rows.
    let q = project(13, 12, false);
    let k = project(5, 12, false);
    for v in [
        project(5, 12, false),
        project(5, 14, false),
        project(5, 14, true),
    ] {
        for tokens in [1, 2, 4, 8, 9] {
            let x = Tensor::<3>::from_data(
                TensorData::new(
                    (0..tokens * cols)
                        .map(|i| ((i * 43 % 173) as f32 - 86.) / 107.)
                        .collect::<Vec<_>>(),
                    [1, tokens, cols],
                ),
                &device,
            );
            let layers = [&q, &k, &v];
            let actual = PackedLinear::forward_shared(layers, x.clone());
            for (out, proj) in actual.into_iter().zip(layers) {
                assert_eq!(
                    out.into_data().as_bytes(),
                    proj.forward(x.clone()).into_data().as_bytes()
                );
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn dspark_routed_mlp_matches_individual_decode_rows_cuda() {
    let device = Device::cuda(0);
    let width = 256;
    let weight = |format, size| {
        let mut raw = new_quant_fixture(format, size);
        for block in raw.chunks_exact_mut(size) {
            let offset = if format == 14 { 208 } else { 0 };
            block[offset..offset + 2].copy_from_slice(&half::f16::from_f32(0.001).to_le_bytes());
            if format == 12 {
                block[2..4].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
            }
        }
        PackedWeight::from_gguf(&raw, Shape::new([2, width, width]), format, &device)
            .unwrap()
            .with_typed_kernels(TensorCoreMode::Off)
    };
    let gate = weight(12, 144);
    let down = weight(14, 210);
    for batch in [2, 4, 8] {
        let x = Tensor::<2>::from_data(
            TensorData::new(
                (0..batch * width)
                    .map(|i| ((i * 43 % 173) as f32 - 86.) / 107.)
                    .collect::<Vec<_>>(),
                [batch, width],
            ),
            &device,
        );
        let ids = Tensor::<2, Int>::from_data(
            TensorData::new([1i32, 0, 0, 1].repeat(batch / 2), [batch, 2]),
            &device,
        );
        let expected = Tensor::cat(
            (0..batch)
                .map(|i| {
                    gate.routed_mlp(
                        &gate,
                        &down,
                        x.clone().slice([i..i + 1, 0..width]),
                        ids.clone().slice([i..i + 1, 0..2]),
                    )
                })
                .collect(),
            0,
        );
        let actual = gate.routed_mlp(&gate, &down, x, ids);
        assert_eq!(
            actual.into_data().as_bytes(),
            expected.into_data().as_bytes()
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn dspark_fused_gate_up_matches_generic_routes_cuda() {
    let device = Device::cuda(0);
    let (rows, columns) = (97usize, 512usize);
    let weight = |seed: usize| {
        let mut raw = new_quant_fixture(12, 144).repeat(4);
        raw.truncate(8 * rows * (columns / 256) * 144);
        for (i, block) in raw.chunks_exact_mut(144).enumerate() {
            let scale = (1 + (i + seed) % 13) as f32 / 131071.;
            block[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
            block[2..4].copy_from_slice(&half::f16::from_f32(0.001).to_le_bytes());
        }
        PackedWeight::from_gguf(&raw, Shape::new([8, rows, columns]), 12, &device)
            .unwrap()
            .with_typed_kernels(TensorCoreMode::Off)
    };
    let (gate, up) = (weight(0), weight(7));
    for batch in [1, 2, 4, 8] {
        let input = Tensor::<2>::from_data(
            TensorData::new(
                (0..batch * columns)
                    .map(|i| ((i * 43 % 173) as f32 - 86.) / 107.)
                    .collect::<Vec<_>>(),
                [batch, columns],
            ),
            &device,
        );
        let project = |routes| gate.routed_swiglu(&up, input.clone(), routes);
        // Include disjoint lists, partial overlap at different ranks, full
        // overlap in reverse order, and duplicates on either side of a pair.
        for pair in [
            [0i32, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7],
            [0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0],
            [1, 1, 7, 2, 4, 3, 0, 6, 2, 2, 0, 3, 5, 4, 1, 7],
            [7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7],
        ] {
            let routes = (0..batch * 8)
                .map(|i| (pair[i % 16] + (i / 16) as i32) % 8)
                .collect::<Vec<_>>();
            let ids = Tensor::<2, Int>::from_data(TensorData::new(routes, [batch, 8]), &device);
            // Two four-route launches use the original matvec on the same input.
            let expected = Tensor::cat(
                vec![
                    project(ids.clone().slice([0..batch, 0..4])),
                    project(ids.clone().slice([0..batch, 4..8])),
                ],
                1,
            );
            let actual = project(ids);
            assert_eq!(
                actual.into_data().as_bytes(),
                expected.into_data().as_bytes()
            );
        }
        let bad = Tensor::<2, Int>::from_data(
            TensorData::new([0i32, -1, 2, 3, 4, 5, 8, 7].repeat(batch), [batch, 8]),
            &device,
        );
        for (i, row) in floats(project(bad).into_data())
            .chunks_exact(rows)
            .enumerate()
        {
            assert!(row.iter().all(|v| v.is_nan() == matches!(i % 8, 1 | 6)));
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn dspark_routed_down_matches_serial_with_repeated_experts_cuda() {
    let device = Device::cuda(0);
    // Three stripes, a non-power-of-two route count, and a partial stripe
    // fallback. Each route has distinct activations even for repeated IDs.
    let ids =
        Tensor::<2, Int>::from_data(TensorData::new(vec![0i32, 2, 1, 1, 0, 2], [2, 3]), &device);
    let input = Tensor::<2>::from_data(
        TensorData::new(
            (0..6 * 768)
                .map(|i| ((i * 43 % 173) as f32 - 86.) / 107.)
                .collect::<Vec<_>>(),
            [6, 768],
        ),
        &device,
    );
    for (format, size) in [(12, 144), (14, 210)] {
        for rows in [192usize, 194] {
            let len = 3 * rows * 3 * size;
            let mut raw = new_quant_fixture(format, size).repeat(4);
            raw.truncate(len);
            for block in raw.chunks_exact_mut(size) {
                let offset = if format == 14 { 208 } else { 0 };
                block[offset..offset + 2]
                    .copy_from_slice(&half::f16::from_f32(0.001).to_le_bytes());
                if format == 12 {
                    block[2..4].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
                }
            }
            let down = PackedWeight::from_gguf(&raw, Shape::new([3, rows, 768]), format, &device)
                .unwrap()
                .with_typed_kernels(TensorCoreMode::Off);
            let expected = Tensor::cat(
                (0..2)
                    .map(|i| {
                        down.routed_matmul(
                            input.clone().slice([i * 3..i * 3 + 3, 0..768]),
                            ids.clone().slice([i..i + 1, 0..3]),
                            true,
                        )
                    })
                    .collect(),
                0,
            );
            let actual = down.routed_matmul(input.clone(), ids.clone(), true);
            assert_eq!(
                actual.into_data().as_bytes(),
                expected.into_data().as_bytes()
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn dspark_fused_down_matches_separate_ordered_reduction_cuda() {
    let device = Device::cuda(0);
    let weight = |format, size, rows, cols, align| {
        let shape = Shape::new([8, rows, cols]);
        let n = 8 * rows * cols / 256;
        let mut raw = new_quant_fixture(format, size).repeat(n.div_ceil(512));
        raw.truncate(n * size);
        for (i, block) in raw.chunks_exact_mut(size).enumerate() {
            let offset = if format == 14 { 208 } else { 0 };
            let scale = (1 + i % 13) as f32 / 131071.;
            block[offset..offset + 2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
            if format == 12 {
                block[2..4].copy_from_slice(&half::f16::from_f32(0.002).to_le_bytes());
            }
        }
        let desc = WeightDesc::new(raw.len(), &shape, format).unwrap();
        PackedWeight::from_mapping(&raw.into(), 0..n * size, desc, &device, align)
            .unwrap()
            .with_typed_kernels(TensorCoreMode::Off)
    };
    let gate = weight(12, 144, 768, 256, false);
    for down in [
        weight(12, 144, 256, 768, false),
        weight(14, 210, 256, 768, false),
        weight(14, 210, 256, 768, true),
    ] {
        for batch in [1usize, 2, 4, 8] {
            assert!(down.supports_fused_down(batch, 8));
            let values = |cols| {
                Tensor::<2>::from_data(
                    TensorData::new(
                        (0..batch * cols)
                            .map(|i| ((i * 43 % 173) as f32 - 86.) / 107.)
                            .collect::<Vec<_>>(),
                        [batch, cols],
                    ),
                    &device,
                )
            };
            let input = values(256);
            let weights = values(8);
            let ids = Tensor::<2, Int>::from_data(
                TensorData::new([7i32, 0, 3, 1, 4, 2, 7, 6].repeat(batch), [batch, 8]),
                &device,
            );
            let separate = gate.routed_mlp(&gate, &down, input.clone(), ids.clone());
            let expected = crate::kernel::combine_expert_outputs(separate, weights.clone(), true);
            let actual = gate.weighted_routed_mlp(&gate, &down, input, ids, weights, true);
            assert_eq!(
                actual.into_data().as_bytes(),
                expected.into_data().as_bytes()
            );
        }
        let ids = Tensor::<2, Int>::from_data(
            TensorData::new(vec![0i32, 1, 2, -1, 4, 5, 8, 7], [1, 8]),
            &device,
        );
        let out = gate.weighted_routed_mlp(
            &gate,
            &down,
            Tensor::ones([1, 256], &device),
            ids,
            Tensor::ones([1, 8], &device),
            true,
        );
        assert!(floats(out.into_data()).iter().all(|v| v.is_nan()));
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires FP8 tensor cores"]
fn fp8_prefill_shared_projections_match_separate_and_preserve_decode_cuda() {
    const COLUMNS: usize = 256;
    let device = Device::cuda(0);
    let DispatchDevice::Cube(cube) = device.as_dispatch() else {
        unreachable!();
    };
    if !typed::fp8::supports(&cube.client(), COLUMNS) {
        return;
    }
    let fixture = quant_fixture(4).0;
    let load = |rows: usize, mode| {
        let mut packed = fixture.repeat(rows.div_ceil(3));
        packed.truncate(rows * 144);
        let weight = PackedWeight::from_gguf(&packed, Shape::new([rows, COLUMNS]), 12, &device)
            .unwrap()
            .with_typed_kernels(mode);
        let mut projection = PackedLinear::new(COLUMNS, rows);
        projection.load(weight);
        projection
    };
    let projections = [17, 64, 65].map(|rows| load(rows, TensorCoreMode::Fp8Prefill));
    let reference = [17, 64, 65].map(|rows| load(rows, TensorCoreMode::QuantizedPrefill));
    let mut full = Vec::new();
    for tokens in [1usize, 63, 64, 65, 1024, 1025] {
        let values = (0..tokens * COLUMNS)
            .map(|i| ((i * 13 % 97) as f32 - 48.0) / 47.0)
            .collect::<Vec<_>>();
        let input = Tensor::<2>::from_data(TensorData::new(values, [tokens, COLUMNS]), &device);
        let actual = PackedLinear::forward_shared(projections.each_ref(), input.clone());
        let comparison = if typed::fp8::supports_batch(tokens) {
            assert!(projections.iter().all(|p| {
                p.weight
                    .as_ref()
                    .unwrap()
                    .prefill_fp8(tokens, &device)
                    .is_some()
            }));
            let pair =
                PackedLinear::forward_shared([&projections[0], &projections[1]], input.clone());
            for (paired, grouped) in pair.into_iter().zip(actual.iter()) {
                assert_eq!(paired.to_data().as_bytes(), grouped.to_data().as_bytes());
            }
            &projections
        } else {
            &reference
        };
        for (index, (a, projection)) in actual.into_iter().zip(comparison).enumerate() {
            let a = a.to_data();
            let b = projection.forward(input.clone()).to_data();
            assert_eq!(a.as_bytes(), b.as_bytes(), "token count {tokens}");
            // A partial last block uses the guarded kernel. Its prefix must
            // be identical to the wide, fully populated CUDA launch.
            if tokens == 1024 {
                full.push(a);
            } else if tokens == 1025 {
                assert!(a.as_bytes().starts_with(full[index].as_bytes()));
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires INT8 tensor cores"]
fn ordered_expert_intermediate_matches_individual_projections_cuda() {
    // Eight routes per expert at 128 tokens, crossing from sparse to full
    // groups at 129. The 768-column case exercises Ada K16 down. The
    // 1024-column case covers async Q4_K gate/up with partial groups.
    check_ordered_intermediate::<32, 512>(&[32, 67, 128, 129, 137]);
    check_ordered_intermediate::<4, 768>(&[128, 129, 137]);
    check_ordered_intermediate::<4, 1024>(&[127, 128, 129, 137]);
}

#[cfg(feature = "cuda")]
fn check_ordered_intermediate<const EXPERTS: usize, const WIDTH: usize>(lengths: &[usize]) {
    let device = Device::cuda(0);
    let DispatchDevice::Cube(cube) = device.as_dispatch() else {
        unreachable!();
    };
    if !crate::kernel::int8_matmul::supports(&cube.client()) {
        return;
    }
    let blocks = EXPERTS * WIDTH * WIDTH / 256;
    let mut q4 = quant_fixture(4).0.repeat(blocks.div_ceil(3));
    q4.truncate(blocks * 144);
    let fixture = new_quant_fixture(14, 210);
    let mut q6 = fixture.repeat((blocks * 210).div_ceil(fixture.len()));
    q6.truncate(blocks * 210);
    let weight = |raw, format| {
        PackedWeight::from_gguf(raw, Shape::new([EXPERTS, WIDTH, WIDTH]), format, &device)
            .unwrap()
            .with_typed_kernels(TensorCoreMode::QuantizedPrefill)
    };
    let gate = weight(q4.as_slice(), 12);
    let down = weight(q6.as_slice(), 14);
    // Compare the prefix across the dispatch boundary with skewed
    // route counts and invalid IDs in the same schedule.
    let mut prefix = None;
    for &tokens in lengths {
        let values = (0..tokens * WIDTH)
            .map(|i| ((i * 43 % 173) as f32 - 86.0) / 107.0)
            .collect::<Vec<_>>();
        let input = Tensor::<2>::from_data(TensorData::new(values, [tokens, WIDTH]), &device);
        let routes = (0..tokens * 2)
            .map(|i| {
                if i.is_multiple_of(31) {
                    -1i32
                } else if i % 2 == 0 {
                    0
                } else {
                    1 + (i / 2 % (EXPERTS - 1)) as i32
                }
            })
            .collect::<Vec<_>>();
        let ids = Tensor::<2, Int>::from_data(TensorData::new(routes, [tokens, 2]), &device);
        let hidden = gate.routed_swiglu(&gate, input.clone(), ids.clone());
        let expected = down.routed_matmul(hidden.reshape([tokens * 2, WIDTH]), ids.clone(), true);
        let actual = gate.routed_mlp(&gate, &down, input, ids);
        let actual = floats(actual.into_data());
        if tokens == 128 {
            prefix = Some(actual.clone());
        } else if tokens == 129 {
            for (&a, &b) in actual.iter().zip(prefix.as_ref().unwrap()) {
                assert!(a == b || (a.is_nan() && b.is_nan()), "{a} != {b}");
            }
        }
        for (a, b) in actual.into_iter().zip(floats(expected.into_data())) {
            assert!(a == b || (a.is_nan() && b.is_nan()), "{a} != {b}");
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires INT8 tensor cores"]
fn shared_activation_projections_match_individual_cuda() {
    const COLUMNS: usize = 256;
    let device = Device::cuda(0);
    let DispatchDevice::Cube(cube) = device.as_dispatch() else {
        unreachable!();
    };
    if !crate::kernel::int8_matmul::supports(&cube.client()) {
        return;
    }
    let q6 = new_quant_fixture(14, 210);
    let weights = [
        (quant_fixture(4).0, 3, 12),
        (q6[2 * 210..4 * 210].to_vec(), 2, 14),
        (f32_bytes(&vec![0.03125; COLUMNS * 5]), 5, 0),
        (quant_fixture(4).0.repeat(2)[144..].to_vec(), 5, 12),
    ];
    let projections = weights.map(|(raw, rows, format)| {
        let mut projection = PackedLinear::new(COLUMNS, rows);
        projection.load(
            PackedWeight::from_gguf(&raw, Shape::new([rows, COLUMNS]), format, &device)
                .unwrap()
                .with_typed_kernels(TensorCoreMode::QuantizedPrefill),
        );
        projection
    });
    for tokens in [1, 35, 67] {
        let values = (0..tokens * COLUMNS)
            .map(|i| ((i * 43 % 173) as f32 - 86.0) / 107.0)
            .collect::<Vec<_>>();
        let input = Tensor::<3>::from_data(TensorData::new(values, [1, tokens, COLUMNS]), &device);
        let outputs = PackedLinear::forward_shared(projections.each_ref(), input.clone());
        for (actual, projection) in outputs.into_iter().zip(&projections) {
            assert_eq!(
                floats(actual.into_data()),
                floats(projection.forward(input.clone()).into_data()),
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires INT8 tensor cores"]
fn mapped_q6_k_pairs_round_trip_cuda() {
    use crate::loader::tests::fixture;

    let device = Device::cuda(0);
    let DispatchDevice::Cube(cube) = device.as_dispatch() else {
        unreachable!();
    };
    if !crate::kernel::int8_matmul::supports(&cube.client()) {
        return;
    }
    let raw = new_quant_fixture(14, 210);
    let file = fixture(vec![
        ("paired", vec![256, 2], 14, raw[..420].to_vec()),
        ("odd", vec![256, 3], 14, raw[..630].to_vec()),
    ]);
    for (name, rows, layout) in [
        ("paired", 2, Format::Q6_K_PAIR_ALIGNED),
        ("odd", 3, Format::Q6_K),
    ] {
        let weight = file
            .loader
            .tensor_gpu_typed(name, &device, TensorCoreMode::QuantizedPrefill, false)
            .unwrap();
        assert_eq!(weight.desc.format, layout);
        assert_eq!(weight.ggml_type(), 14);
        assert_eq!(weight.gguf_bytes().unwrap(), raw[..rows * 210]);
        let ids = Tensor::<2, Int>::from_data([[1, 0]], &device);
        let canonical = file.loader.tensor_gpu(name, &device).unwrap();
        assert_eq!(
            floats(weight.embedding(ids.clone()).into_data()),
            floats(canonical.embedding(ids).into_data())
        );
    }
}

fn floats(data: TensorData) -> Vec<f32> {
    if let DType::QFloat(scheme) = data.dtype() {
        let (values, scales) = burn::tensor::quantization::QuantizedBytes {
            bytes: data.bytes().clone(),
            scheme,
            shape: data.shape().clone(),
        }
        .into_vec_i8();
        values
            .iter()
            .enumerate()
            .map(|(i, &v)| v as f32 * scales.block[i / 32])
            .collect()
    } else {
        data.try_to_vec::<f32>().unwrap()
    }
}

fn q8_reference(input: &[f32]) -> Vec<f32> {
    let mut rounded = Vec::with_capacity(input.len());
    for block in input.chunks_exact(32) {
        let maximum = block.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let d = maximum / 127.0;
        rounded.extend(block.iter().map(|&x| {
            if d > 0.0 {
                (x / d).round_ties_even().clamp(-127.0, 127.0) * d
            } else {
                0.0
            }
        }));
    }
    rounded
}

fn check(
    weight: &PackedWeight,
    raw: &[u8],
    format: u32,
    expert: usize,
    reference: &[f32],
    device: &Device,
    tag: &str,
) {
    let (n, k) = (weight.desc.rows, weight.desc.columns);
    for m in [1, 3, 17, 32, 33, 64, 65, 129] {
        let mut x: Vec<f32> = (0..m * k)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) / 13.0)
            .collect();
        let uses_q8 = weight.q8_activations && !matches!(format, 0 | 1);
        if uses_q8 {
            for block in x.chunks_exact_mut(32).step_by(3) {
                block.fill(0.0);
            }
        }
        let reference_x = if uses_q8 { q8_reference(&x) } else { x.clone() };
        // Exercise a genuinely noncontiguous activation view as well.
        let transposed: Vec<f32> = (0..k)
            .flat_map(|i| {
                (0..m).map({
                    let x = &x;
                    move |row| x[row * k + i]
                })
            })
            .collect();
        let input = Tensor::<2>::from_data(TensorData::new(transposed, [k, m]), device).transpose();
        let actual = weight
            .matmul(input, expert)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let mut max_error = 0.0f64;
        for row in 0..m {
            for col in 0..n {
                let terms = reference[col * k..(col + 1) * k]
                    .iter()
                    .zip(&reference_x[row * k..(row + 1) * k]);
                let expected: f64 = terms.clone().map(|(&a, &b)| a as f64 * b as f64).sum();
                let norm: f64 = terms.map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
                let error = (actual[row * n + col] as f64 - expected).abs();
                max_error = max_error.max(error);
                assert!(
                    error <= 1e-5 * (1.0 + norm),
                    "{tag},m={m},row={row},col={col}: {} != {expected}, error {error}, norm {norm}",
                    actual[row * n + col]
                );
            }
        }
        println!(
            "{tag},m={m}: {n} outputs, K={k}, payload={} bytes, max error={max_error}",
            weight.resident_bytes()
        );
        if let Some(dir) = std::env::var_os("GGUF_MATMUL_REFERENCE_DIR") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            let prefix = dir.join(format!("{tag}_m{m}"));
            std::fs::write(prefix.with_extension("bin"), raw).unwrap();
            std::fs::write(prefix.with_extension("x"), f32_bytes(&reference_x)).unwrap();
            std::fs::write(prefix.with_extension("out"), f32_bytes(&actual)).unwrap();
            std::fs::write(
                prefix.with_extension("meta"),
                format!("{format} {m} {n} {k}\n"),
            )
            .unwrap();
        }
    }
}

#[test]
#[ignore = "requires CubeCL with BURN_GGUF_PORTABLE=1"]
fn portable_routed_swiglu_matches_separate_mixed_projections() {
    assert!(portable::force(), "set BURN_GGUF_PORTABLE=1");
    let device = Device::default();
    let mut q4 = quant_fixture(4).0.repeat(2);
    q4[3 * 144..].rotate_left(144);
    let q6 = new_quant_fixture(14, 210);
    let gate = PackedWeight::from_gguf(&q4, Shape::new([2, 3, 256]), 12, &device).unwrap();
    let up = PackedWeight::from_gguf(&q6[..6 * 210], Shape::new([2, 3, 256]), 14, &device).unwrap();
    let input = Tensor::<2>::from_data(
        TensorData::new(
            (0..256)
                .map(|i| (i % 11) as f32 / 32.0 - 0.125)
                .collect::<Vec<_>>(),
            [1, 256],
        ),
        &device,
    );
    let ids = Tensor::<2, Int>::from_ints([[1, 0]], &device);
    let separate = floats(
        (burn::tensor::activation::silu(gate.routed_matmul(input.clone(), ids.clone(), false))
            * up.routed_matmul(input.clone(), ids.clone(), false))
        .to_data(),
    );
    let fused = floats(gate.routed_swiglu(&up, input, ids).to_data());
    for (got, want) in fused.into_iter().zip(separate) {
        assert!(
            (got - want).abs() <= 2e-5 * (1.0 + want.abs()),
            "{got} != {want}"
        );
    }
}

#[test]
#[ignore = "requires CubeCL"]
fn native_gguf_quantized_matmul() {
    let device = Device::default();
    for (format, size) in [
        (0, 0),
        (1, 2),
        (8, 34),
        (12, 144),
        (13, 176),
        (14, 210),
        (16, 66),
        (18, 98),
        (22, 82),
        (23, 136),
        (29, 56),
    ] {
        let k = if matches!(format, 0 | 1) { 19 } else { 256 };
        let n = 5;
        let raw = match format {
            1 => (0..n * k)
                .flat_map(|i| half::f16::from_f32((i as f32 % 17.0 - 8.0) / 11.0).to_le_bytes())
                .collect(),
            0 => f32_bytes(
                &(0..n * k)
                    .map(|i| (i as f32 % 17.0 - 8.0) / 11.0)
                    .collect::<Vec<_>>(),
            ),
            8 => {
                let mut v = Vec::new();
                for b in 0..n * k / 32 {
                    // Native FP16 conversion must preserve subnormal scales
                    // and signed zero, including in exact embedding readback.
                    let scale = match b {
                        0 => half::f16::from_bits(1),
                        1 => half::f16::from_bits(0x8001),
                        2 => half::f16::NEG_ZERO,
                        _ => half::f16::from_f32((b % 7 + 1) as f32 / 8.0),
                    };
                    v.extend_from_slice(&scale.to_le_bytes());
                    v.extend((0..32).map(|j| ((j + b) % 255) as u8));
                }
                v
            }
            12 | 13 => {
                let (b, _) = quant_fixture(if format == 12 { 4 } else { 5 });
                let mut r = b.clone();
                r.extend_from_slice(&b[..2 * size]);
                r
            }
            _ => {
                let b = new_quant_fixture(format, size);
                b[2 * size..7 * size].to_vec()
            }
        };
        // Cross block and row boundaries in the fused decoder, including an
        // odd number of blocks so row addresses cannot assume power-of-two K.
        let (raw, k) = if matches!(format, 0 | 1) {
            (raw, k)
        } else {
            (raw.repeat(3), k * 3)
        };
        let reference = floats(
            decode_tensor(
                &raw,
                Shape::new([n, k]),
                gguf_rs::GGMLType::try_from(format).unwrap(),
            )
            .unwrap(),
        );
        let weight = PackedWeight::from_gguf(&raw, Shape::new([n, k]), format, &device).unwrap();
        assert_eq!(weight.resident_bytes(), raw.len());
        assert_eq!(weight.storage.dtype(), DType::U8);
        if format != 0 {
            assert!(weight.resident_bytes() < n * k * 4);
        }
        check(
            &weight,
            &raw,
            format,
            0,
            &reference,
            &device,
            &format!("synthetic_{format}"),
        );
        check(
            &weight.clone().with_q8_activations(true),
            &raw,
            format,
            0,
            &reference,
            &device,
            &format!("q8_synthetic_{format}"),
        );

        let ids = Tensor::<2, Int>::from_ints([[4, 0, 2]], &device);
        let embedding = weight.embedding(ids).to_data().try_to_vec::<f32>().unwrap();
        let expected: Vec<f32> = [4, 0, 2]
            .iter()
            .flat_map(|&r| reference[r * k..(r + 1) * k].iter().copied())
            .collect();
        assert_eq!(embedding, expected, "embedding format {format}");
        // Expert selection uses a byte offset into the packed payload, not a dense slice.
        let row_bytes = raw.len() / n;
        let second: Vec<u8> = raw
            .chunks_exact(row_bytes)
            .rev()
            .flatten()
            .copied()
            .collect();
        let reference_second: Vec<f32> =
            reference.chunks_exact(k).rev().flatten().copied().collect();
        let mut expert_bytes = raw.clone();
        expert_bytes.extend_from_slice(&second);
        let experts =
            PackedWeight::from_gguf(&expert_bytes, Shape::new([2, n, k]), format, &device).unwrap();
        check(
            &experts,
            &second,
            format,
            1,
            &reference_second,
            &device,
            &format!("expert_{format}"),
        );
        check(
            &experts.clone().with_q8_activations(true),
            &second,
            format,
            1,
            &reference_second,
            &device,
            &format!("q8_expert_{format}"),
        );

        // Distinct gate/up weights and per-token expert orders catch buffer
        // ordering mistakes in the fused SwiGLU launch and its inline metadata.
        let mut up_bytes = second.clone();
        up_bytes.extend_from_slice(&raw);
        let up =
            PackedWeight::from_gguf(&up_bytes, Shape::new([2, n, k]), format, &device).unwrap();
        let x: Vec<f32> = (0..2 * k).map(|i| (i as f32 % 7.0 - 3.0) * 0.001).collect();
        let x = Tensor::<2>::from_data(TensorData::new(x, [2, k]), &device);
        let ids = Tensor::<2, Int>::from_ints([[0, 1], [1, 0]], &device);
        let expected =
            (burn::tensor::activation::silu(experts.routed_matmul(x.clone(), ids.clone(), false))
                * up.routed_matmul(x.clone(), ids.clone(), false))
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let fused = experts
            .routed_swiglu(&up, x.clone(), ids.clone())
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (&a, &b) in fused.iter().zip(&expected) {
            assert!(
                (a - b).abs() <= 2e-5 * (1.0 + b.abs()),
                "fused format {format}: {a} != {b}"
            );
        }
        if format != 0 {
            let quantized = experts.clone().with_q8_activations(true);
            let quantized_up = up.clone().with_q8_activations(true);
            let ids = Tensor::<2, Int>::from_ints([[0, 1], [1, 0]], &device);
            for expanded in [false, true] {
                let rows = if expanded { 4 } else { 2 };
                let input: Vec<f32> = (0..rows * k)
                    .map(|i| ((i * 13 % 31) as f32 - 15.0) * 0.001)
                    .collect();
                let rounded = if format == 1 {
                    input.clone()
                } else {
                    q8_reference(&input)
                };
                let actual = quantized
                    .routed_matmul(
                        Tensor::<2>::from_data(TensorData::new(input, [rows, k]), &device),
                        ids.clone(),
                        expanded,
                    )
                    .to_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                for token in 0..2 {
                    for choice in 0..2 {
                        for col in 0..n {
                            let expert = if token == 0 { choice } else { 1 - choice };
                            let matrix = if expert == 0 {
                                &reference
                            } else {
                                &reference_second
                            };
                            let row = if expanded { token * 2 + choice } else { token };
                            let terms = matrix[col * k..(col + 1) * k]
                                .iter()
                                .zip(&rounded[row * k..(row + 1) * k]);
                            let expected: f64 =
                                terms.clone().map(|(&w, &x)| w as f64 * x as f64).sum();
                            let norm: f64 = terms.map(|(&w, &x)| (w as f64 * x as f64).abs()).sum();
                            let value = actual[(token * 2 + choice) * n + col] as f64;
                            assert!(
                                (value - expected).abs() <= 1e-5 * (1.0 + norm),
                                "routed Q8 format {format}, expanded={expanded}: {value} != {expected}"
                            );
                        }
                    }
                }
            }
            let input = Tensor::<2>::from_data(
                TensorData::new(
                    (0..2 * k)
                        .map(|i| ((i % 7) as f32 - 3.0) * 0.001)
                        .collect::<Vec<_>>(),
                    [2, k],
                ),
                &device,
            );
            let expected = (burn::tensor::activation::silu(quantized.routed_matmul(
                input.clone(),
                ids.clone(),
                false,
            )) * quantized_up.routed_matmul(input.clone(), ids.clone(), false))
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
            let actual = quantized
                .routed_swiglu(&quantized_up, input, ids)
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
            for (a, b) in actual.iter().zip(expected) {
                assert!(
                    (a - b).abs() <= 2e-5 * (1.0 + b.abs()),
                    "fused Q8 format {format}: {a} != {b}"
                );
            }
        }
        if format == 8 {
            // Mixed gate/up formats must take the unfused compatibility path.
            let up_floats: Vec<f32> = reference_second.iter().chain(&reference).copied().collect();
            let up_f32 =
                PackedWeight::from_gguf(&f32_bytes(&up_floats), Shape::new([2, n, k]), 0, &device)
                    .unwrap();
            let fallback = experts
                .routed_swiglu(&up_f32, x, ids)
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
            for (&a, &b) in fallback.iter().zip(&expected) {
                assert!(
                    (a - b).abs() <= 2e-5 * (1.0 + b.abs()),
                    "mixed-format SwiGLU: {a} != {b}"
                );
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and NORTH_GGUF; real samples stay on this machine"]
fn north_native_quantized_matmul_cuda() {
    let device: Device = burn::backend::CudaDevice::default().into();
    let loader = crate::loader::GgufLoader::open(&std::env::var("NORTH_GGUF").unwrap()).unwrap();
    let mut covered = std::collections::BTreeSet::new();
    for tensor in loader.model().tensors() {
        if tensor.shape.len() < 2 || covered.contains(&tensor.kind) {
            continue;
        }
        let format = tensor.kind;
        let k = tensor.shape[0] as usize;
        let (block, size) = format_layout(format).unwrap();
        let row_bytes = k / block * size;
        let raw = loader.tensor_bytes(tensor).unwrap();
        let total_rows = raw.len() / row_bytes;
        if total_rows < 5 {
            continue;
        }
        let mut samples = Vec::new();
        for row in [0, 1, total_rows / 2, total_rows - 2, total_rows - 1] {
            samples.extend_from_slice(&raw[row * row_bytes..(row + 1) * row_bytes]);
        }
        let reference = floats(
            decode_tensor(
                &samples,
                Shape::new([5, k]),
                gguf_rs::GGMLType::try_from(format).unwrap(),
            )
            .unwrap(),
        );
        let weight =
            PackedWeight::from_gguf(&samples, Shape::new([5, k]), format, &device).unwrap();
        assert_eq!(weight.resident_bytes(), samples.len());
        check(
            &weight,
            &samples,
            format,
            0,
            &reference,
            &device,
            &format!("north_{format}"),
        );
        check(
            &weight.clone().with_q8_activations(true),
            &samples,
            format,
            0,
            &reference,
            &device,
            &format!("q8_north_{format}"),
        );

        covered.insert(format);
    }
    for required in [
        gguf_rs::GGMLType::F32 as u32,
        gguf_rs::GGMLType::Q6_K as u32,
    ] {
        assert!(
            covered.contains(&required),
            "North checkpoint had no matrix samples for {required:?}"
        );
    }
    assert!(
        covered.contains(&(gguf_rs::GGMLType::Q4_K as u32))
            || covered.contains(&(gguf_rs::GGMLType::Q5_K as u32)),
        "North checkpoint had no Q4_K or Q5_K matrix samples"
    );
}

#[test]
#[ignore = "requires CubeCL"]
fn native_gguf_backward() {
    let device = Device::default().autodiff();
    for (format, size) in [
        (0, 0),
        (8, 34),
        (12, 144),
        (13, 176),
        (14, 210),
        (16, 66),
        (18, 98),
        (22, 82),
        (23, 136),
    ] {
        let (m, n, k) = (3, 3, if format == 0 { 19 } else { 256 });
        let raw = match format {
            0 => f32_bytes(
                &(0..n * k)
                    .map(|i| ((i * 7 % 17) as f32 - 8.0) / 13.0)
                    .collect::<Vec<_>>(),
            ),
            8 => (0..n * k / 32)
                .flat_map(|b| {
                    let mut v = half::f16::from_f32((b % 3 + 1) as f32 / 128.0)
                        .to_le_bytes()
                        .to_vec();
                    v.extend((0..32).map(|j| ((j * 3 + b) % 127) as u8));
                    v
                })
                .collect(),
            12 | 13 => quant_fixture(if format == 12 { 4 } else { 5 }).0,
            _ => new_quant_fixture(format, size)[..n * size].to_vec(),
        };
        let decoded = floats(
            decode_tensor(
                &raw,
                Shape::new([n, k]),
                gguf_rs::GGMLType::try_from(format).unwrap(),
            )
            .unwrap(),
        );
        let weight = PackedWeight::from_gguf(&raw, Shape::new([n, k]), format, &device)
            .unwrap()
            .require_grad();
        let input = (0..m * k)
            .map(|i| ((i * 5 % 31) as f32 - 15.0) / 17.0)
            .collect::<Vec<_>>();
        let adjoint = (0..m * n)
            .map(|i| (i as f32 - 4.0) / 7.0)
            .collect::<Vec<_>>();
        let x =
            Tensor::<2>::from_data(TensorData::new(input.clone(), [m, k]), &device).require_grad();
        let dy = Tensor::<2>::from_data(TensorData::new(adjoint.clone(), [m, n]), &device);
        let y = weight.matmul(x.clone(), 0);
        let mut gradients = (y * dy).sum().backward();
        let dx = x
            .grad_remove(&mut gradients)
            .unwrap()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let dw = weight
            .grad_remove(&mut gradients)
            .unwrap()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for token in 0..m {
            for col in 0..k {
                let expected = (0..n)
                    .map(|r| adjoint[token * n + r] as f64 * decoded[r * k + col] as f64)
                    .sum::<f64>();
                assert!(
                    (dx[token * k + col] as f64 - expected).abs() < 2e-5 * (1.0 + expected.abs()),
                    "format {format}, dx[{token},{col}]"
                );
            }
        }
        for row in 0..n {
            for col in 0..k {
                let expected = (0..m)
                    .map(|t| adjoint[t * n + row] as f64 * input[t * k + col] as f64)
                    .sum::<f64>();
                assert!(
                    (dw[row * k + col] as f64 - expected).abs() < 2e-5 * (1.0 + expected.abs()),
                    "format {format}, dw[{row},{col}]: actual {}, expected {expected}",
                    dw[row * k + col]
                );
            }
        }
        assert!(weight.grad_remove(&mut gradients).is_none());
        // Backward must neither re-encode nor mutate the packed source bytes.
        assert_eq!(
            weight.storage.clone().to_data().try_to_vec::<u8>().unwrap(),
            raw
        );
        let frozen = PackedWeight::from_gguf(&raw, Shape::new([n, k]), format, &device).unwrap();
        let mut transposed = Vec::with_capacity(m * k);
        for col in 0..k {
            for token in 0..m {
                transposed.push(input[token * k + col]);
            }
        }
        let noncontiguous = Tensor::<2>::from_data(TensorData::new(transposed, [k, m]), &device)
            .transpose()
            .require_grad();
        let mut g = frozen.matmul(noncontiguous.clone(), 0).sum().backward();
        let dx = noncontiguous
            .grad_remove(&mut g)
            .unwrap()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for token in 0..m {
            for col in 0..k {
                let expected = (0..n).map(|r| decoded[r * k + col] as f64).sum::<f64>();
                assert!(
                    (dx[token * k + col] as f64 - expected).abs() < 2e-5 * (1.0 + expected.abs())
                );
            }
        }
        assert!(frozen.grad(&g).is_none());
        println!("format {format}: packed input and weight gradients match scalar reference");
    }
}

#[test]
#[ignore = "requires CubeCL"]
fn native_gguf_tied_embedding_backward() {
    let device = Device::default().autodiff();
    let (rows, cols) = (7, 32);
    let dense = (0..rows * cols)
        .map(|i| (i as f32 % 13.0 - 6.0) / 11.0)
        .collect::<Vec<_>>();
    let weight = PackedWeight::from_gguf(&f32_bytes(&dense), Shape::new([rows, cols]), 0, &device)
        .unwrap()
        .require_grad();
    let ids = [2i32, 2, 5];
    let embedded = weight
        .embedding(Tensor::<2, Int>::from_data([ids], &device))
        .reshape([3, cols]);
    let logits = weight.matmul(embedded, 0);
    let mut grads = logits.sum().backward();
    let actual = weight
        .grad_remove(&mut grads)
        .unwrap()
        .to_data()
        .try_to_vec::<f32>()
        .unwrap();
    for row in 0..rows {
        for col in 0..cols {
            let head = ids
                .iter()
                .map(|&id| dense[id as usize * cols + col])
                .sum::<f32>();
            let embed = ids.iter().filter(|&&id| id as usize == row).count() as f32
                * (0..rows).map(|r| dense[r * cols + col]).sum::<f32>();
            assert!((actual[row * cols + col] - head - embed).abs() < 1e-4);
        }
    }
}

#[test]
#[ignore = "requires CubeCL"]
fn native_gguf_tiled_input_adjoint() {
    let device = Device::default().autodiff();
    // Cross both tile tails, and use enough output rows to cross reduction tiles.
    for format in [0, 12, 14] {
        let (m, n, k) = (11, 37, if format == 0 { 45 } else { 256 });
        let raw = if format == 0 {
            f32_bytes(
                &(0..n * k)
                    .map(|i| ((i * 7 % 31) as f32 - 15.) / 37.)
                    .collect::<Vec<_>>(),
            )
        } else {
            let fixture = if format == 12 {
                quant_fixture(4).0
            } else {
                new_quant_fixture(14, 210)
            };
            let block_size = if format == 12 { 144 } else { 210 };
            (0..n)
                .flat_map(|row| {
                    let mut block = fixture[..block_size].to_vec();
                    let offset = if format == 12 { 0 } else { 208 };
                    let scale = if format == 12 {
                        1. / 4096.
                    } else {
                        1. / 32768.
                    };
                    block[offset..offset + 2].copy_from_slice(
                        &half::f16::from_f32(scale * (1 + row % 3) as f32).to_le_bytes(),
                    );
                    if format == 12 {
                        block[2..4].copy_from_slice(&half::f16::from_f32(1. / 8192.).to_le_bytes());
                    }
                    block
                })
                .collect()
        };
        let decoded = floats(
            decode_tensor(
                &raw,
                Shape::new([n, k]),
                gguf_rs::GGMLType::try_from(format).unwrap(),
            )
            .unwrap(),
        );
        let weight = PackedWeight::from_gguf(&raw, Shape::new([n, k]), format, &device).unwrap();
        let x = Tensor::<2>::zeros([m, k], &device).require_grad();
        let dy: Vec<_> = (0..m * n)
            .map(|i| ((i * 3 % 23) as f32 - 11.) / 17.)
            .collect();
        let loss = (weight.matmul(x.clone(), 0)
            * Tensor::<2>::from_data(TensorData::new(dy.clone(), [m, n]), &device))
        .sum();
        let gradients = loss.backward();
        let dx = x
            .grad(&gradients)
            .unwrap()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for token in 0..m {
            for col in 0..k {
                let expected: f64 = (0..n)
                    .map(|r| dy[token * n + r] as f64 * decoded[r * k + col] as f64)
                    .sum();
                assert!(
                    (dx[token * k + col] as f64 - expected).abs() < 2e-5 * (1. + expected.abs()),
                    "format {format}, token {token}, column {col}: actual={} expected={expected}",
                    dx[token * k + col]
                );
            }
        }
        assert!(weight.grad(&gradients).is_none());
        assert_eq!(weight.gguf_bytes().unwrap(), raw);
        println!("tiled format {format}: input adjoint matches scalar F64 reference");
    }
}

#[test]
#[cfg(all(feature = "metal", target_os = "macos"))]
#[ignore = "requires Metal"]
fn native_gguf_quantized_matmul_metal() {
    let device = Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice);
    for format in [0, 1, 8, 12, 13, 14, 23] {
        let n = 5;
        let k = if matches!(format, 0 | 1) { 19 } else { 768 };
        let raw = match format {
            0 => f32_bytes(
                &(0..n * k)
                    .map(|i| (i as f32 % 17. - 8.) / 11.)
                    .collect::<Vec<_>>(),
            ),
            1 => (0..n * k)
                .flat_map(|i| half::f16::from_f32((i as f32 % 17. - 8.) / 11.).to_le_bytes())
                .collect(),
            8 => {
                let mut v = Vec::new();
                for b in 0..n * k / 32 {
                    v.extend_from_slice(
                        &half::f16::from_f32((b % 7 + 1) as f32 / 8.).to_le_bytes(),
                    );
                    v.extend((0..32).map(|j| ((j + b) % 255) as u8));
                }
                v
            }
            12 | 13 => {
                let (b, _) = quant_fixture(if format == 12 { 4 } else { 5 });
                let size = if format == 12 { 144 } else { 176 };
                let mut r = b.clone();
                r.extend_from_slice(&b[..2 * size]);
                r.repeat(3)
            }
            14 => new_quant_fixture(14, 210)[2 * 210..7 * 210].repeat(3),
            23 => new_quant_fixture(23, 136)[2 * 136..7 * 136].repeat(3),
            _ => unreachable!(),
        };
        let reference = floats(
            decode_tensor(
                &raw,
                Shape::new([n, k]),
                gguf_rs::GGMLType::try_from(format).unwrap(),
            )
            .unwrap(),
        );
        let weight = PackedWeight::from_gguf(&raw, Shape::new([n, k]), format, &device).unwrap();
        assert_eq!(weight.resident_bytes(), raw.len());
        check(
            &weight,
            &raw,
            format,
            0,
            &reference,
            &device,
            &format!("metal-{format}"),
        );
        let ids = Tensor::<2, Int>::from_data([[4, 0, 2]], &device);
        let emb = weight.embedding(ids).to_data().try_to_vec::<f32>().unwrap();
        for (i, row) in [4, 0, 2].into_iter().enumerate() {
            for j in 0..k {
                assert!(
                    (emb[i * k + j] - reference[row * k + j]).abs()
                        < 1e-5 * (1. + reference[row * k + j].abs()),
                    "embedding format {format}"
                );
            }
        }
        // Exercise nonzero expert offset separately from the first matrix.
        let weights =
            PackedWeight::from_gguf(&raw.repeat(2), Shape::new([2, n, k]), format, &device)
                .unwrap();
        check(
            &weights,
            &raw,
            format,
            1,
            &reference,
            &device,
            &format!("metal-expert-{format}"),
        );
        if format == 0 {
            // A real Qwen3 prefill exceeds WGPU's 65535-group X limit.
            // Check the transition to the second grid row and the last row.
            let m = 53001;
            let out = weight
                .matmul(Tensor::<2>::ones([m, k], &device), 0)
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
            for row in [0, 65535 * 4 / n, m - 1] {
                for col in 0..n {
                    let expected: f32 = reference[col * k..(col + 1) * k].iter().sum();
                    assert!(
                        (out[row * n + col] - expected).abs() < 1e-5,
                        "Metal grid boundary row {row}, col {col}"
                    );
                }
            }
        }
    }
}

#[test]
#[cfg(all(feature = "metal", target_os = "macos"))]
#[ignore = "requires Metal"]
fn native_gguf_quantized_decode_tails_metal() {
    let device = Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice);
    for (format, size) in [(12, 144), (13, 176), (14, 210), (23, 136)] {
        let fixture = match format {
            12 => quant_fixture(4).0,
            13 => quant_fixture(5).0,
            _ => new_quant_fixture(format, size),
        };
        // Single blocks and nonmultiples of the SIMD's block subdivision,
        // including an odd final output row and a distinct nonzero expert.
        for n in [1, 9] {
            for k in [256, 512, 1024, 1280] {
                let raw: Vec<_> = fixture
                    .iter()
                    .copied()
                    .cycle()
                    .take(n * k / 256 * size)
                    .collect();
                let dense = floats(
                    decode_tensor(
                        &raw,
                        Shape::new([n, k]),
                        gguf_rs::GGMLType::try_from(format).unwrap(),
                    )
                    .unwrap(),
                );
                let mut experts = vec![0; raw.len()];
                experts.extend_from_slice(&raw);
                let weight =
                    PackedWeight::from_gguf(&experts, Shape::new([2, n, k]), format, &device)
                        .unwrap();
                let x: Vec<_> = (0..k).map(|i| ((i * 7 % 23) as f32 - 11.) / 13.).collect();
                let actual = weight
                    .matmul(
                        Tensor::<2>::from_data(TensorData::new(x.clone(), [1, k]), &device),
                        1,
                    )
                    .to_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                for row in 0..n {
                    let products = dense[row * k..(row + 1) * k]
                        .iter()
                        .zip(&x)
                        .map(|(&w, &x)| w as f64 * x as f64);
                    let expected: f64 = products.clone().sum();
                    let norm: f64 = products.map(f64::abs).sum();
                    assert!(
                        (actual[row] as f64 - expected).abs() <= 1e-5 * (1. + norm),
                        "format={format} N={n} K={k} row={row}: {} != {expected}",
                        actual[row]
                    );
                }
            }
        }
    }
}

#[test]
#[cfg(all(feature = "metal", target_os = "macos"))]
#[ignore = "requires Metal; run with BURN_GGUF_METAL_MMA=1"]
fn native_gguf_quantized_gemm_metal() {
    assert_eq!(std::env::var("BURN_GGUF_METAL_MMA").as_deref(), Ok("1"));
    let device = Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice);
    for format in [0, 1, 8, 12, 13, 14, 23] {
        for n in [32, 33].into_iter().chain((format == 13).then_some(2048)) {
            let k = if matches!(format, 0 | 1) { 35 } else { 768 };
            let raw = match format {
                0 => f32_bytes(
                    &(0..n * k)
                        .map(|i| ((i * 7 % 29) as f32 - 14.) / 17.)
                        .collect::<Vec<_>>(),
                ),
                1 => (0..n * k)
                    .flat_map(|i| {
                        half::f16::from_f32(((i * 7 % 29) as f32 - 14.) / 17.).to_le_bytes()
                    })
                    .collect(),
                8 => {
                    let mut raw = Vec::new();
                    for b in 0..n * k / 32 {
                        raw.extend_from_slice(
                            &half::f16::from_f32((b % 7 + 1) as f32 / 16.).to_le_bytes(),
                        );
                        raw.extend((0..32).map(|i| ((b * 7 + i) % 255) as u8));
                    }
                    raw
                }
                12 | 13 => {
                    let (blocks, _) = quant_fixture(if format == 12 { 4 } else { 5 });
                    let size = if format == 12 { 144 } else { 176 };
                    blocks.repeat(n * k / 256 / 3 + 1)[..n * k / 256 * size].to_vec()
                }
                14 | 23 => {
                    let size = if format == 14 { 210 } else { 136 };
                    new_quant_fixture(format, size)[..n * k / 256 * size].to_vec()
                }
                _ => unreachable!(),
            };
            let expected = floats(
                decode_tensor(
                    &raw,
                    Shape::new([n, k]),
                    gguf_rs::GGMLType::try_from(format).unwrap(),
                )
                .unwrap(),
            );
            let w = PackedWeight::from_gguf(&raw, Shape::new([2, n, k]), format, &device);
            assert!(w.is_err());
            let w = PackedWeight::from_gguf(&raw.repeat(2), Shape::new([2, n, k]), format, &device)
                .unwrap();
            // Covers full/partial matrix tiles, the large-batch workspace path,
            // noncontiguous inputs, signed/subnormal scales and expert 1.
            check(
                &w,
                &raw,
                format,
                1,
                &expected,
                &device,
                &format!("matrix-{format}"),
            );
        }
    }
}

#[test]
#[cfg(all(feature = "metal", target_os = "macos"))]
#[ignore = "requires Metal"]
fn native_gguf_iq_codebooks_metal() {
    let device = Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice);
    for (format, size) in [(16, 66), (18, 98), (22, 82), (29, 56)] {
        let raw = new_quant_fixture(format, size);
        let kind = || gguf_rs::GGMLType::try_from(format).unwrap();
        let dense = floats(decode_tensor(&raw, Shape::new([512, 256]), kind()).unwrap());
        let weights =
            PackedWeight::from_gguf(&raw, Shape::new([512, 256]), format, &device).unwrap();
        assert_eq!(weights.resident_bytes(), raw.len());
        let ids = (0..512).rev().collect::<Vec<i32>>();
        let actual = weights
            .embedding(Tensor::<2, Int>::from_data(
                TensorData::new(ids.clone(), [1, 512]),
                &device,
            ))
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (row, id) in ids.into_iter().enumerate() {
            // Half inputs and codebook scaling are powers-of-two operations;
            // ordinary F32 values should match exactly, including subnormals.
            assert_eq!(
                &actual[row * 256..(row + 1) * 256],
                &dense[id as usize * 256..(id as usize + 1) * 256],
                "embedding format {} at row {id}",
                kind(),
            );
        }

        let (n, k) = (5, 768);
        let selected = &raw[2 * size..(2 + n * k / 256) * size];
        let mut experts = vec![0; selected.len()];
        experts.extend_from_slice(selected);
        let reference = floats(decode_tensor(selected, Shape::new([n, k]), kind()).unwrap());
        let weight =
            PackedWeight::from_gguf(&experts, Shape::new([2, n, k]), format, &device).unwrap();
        check(
            &weight,
            selected,
            format,
            1,
            &reference,
            &device,
            &format!("metal-iq-{}", kind()),
        );
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires native Metal"]
fn cubecl_all_packed_formats_native_metal() {
    check_all_cubecl_formats(Device::metal());
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires Metal and BURN_GGUF_PORTABLE=1"]
fn cubecl_all_packed_formats_metal() {
    all_cubecl_formats(Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and BURN_GGUF_PORTABLE=1"]
fn cubecl_all_packed_formats_cuda() {
    all_cubecl_formats(Device::cuda(0));
}

fn packed_reference_f32(format: u32, raw: &[u8], shape: Shape) -> Vec<f32> {
    let kind = gguf_rs::GGMLType::try_from(format).unwrap();
    let data = decode_tensor(raw, shape, kind).unwrap();
    match format {
        24 => data
            .try_to_vec::<i8>()
            .unwrap()
            .into_iter()
            .map(|v| v as f32)
            .collect(),
        25 => data
            .try_to_vec::<i16>()
            .unwrap()
            .into_iter()
            .map(|v| v as f32)
            .collect(),
        26 => data
            .try_to_vec::<i32>()
            .unwrap()
            .into_iter()
            .map(|v| v as f32)
            .collect(),
        30 => data
            .try_to_vec::<half::bf16>()
            .unwrap()
            .into_iter()
            .map(|v| v.to_f32())
            .collect(),
        27 => data
            .try_to_vec::<i64>()
            .unwrap()
            .into_iter()
            .map(|v| v as f32)
            .collect(),
        28 => data
            .try_to_vec::<f64>()
            .unwrap()
            .into_iter()
            .map(|v| v as f32)
            .collect(),
        _ => floats(data),
    }
}

fn all_cubecl_formats(device: Device) {
    assert!(
        portable::force(),
        "set BURN_GGUF_PORTABLE=1 to test every CubeCL format"
    );
    check_all_cubecl_formats(device);
}

fn check_all_cubecl_formats(device: Device) {
    let formats: Vec<_> = (0..44)
        .filter(|&format| format_layout(format).is_ok())
        .collect();
    assert_eq!(formats.len(), 36);

    for format in formats {
        eprintln!("Testing packed GGML type {format}");
        let (block, _) = format_layout(format).unwrap();
        let raw = all_cubecl_fixture(format, 512, true);
        let weight =
            PackedWeight::from_gguf(&raw, Shape::new([512, block]), format, &device).unwrap();
        assert_eq!(weight.resident_bytes(), raw.len());
        let sel: Vec<i32> = (0..512).rev().collect();
        let actual = weight
            .embedding(Tensor::<2, Int>::from_data(
                TensorData::new(sel.clone(), [1, 512]),
                &device,
            ))
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected = packed_reference_f32(format, &raw, Shape::new([512, block]));
        for (row, id) in sel.into_iter().enumerate() {
            for j in 0..block {
                let a = actual[row * block + j];
                let b = expected[id as usize * block + j];
                // The shader may flush F32 subnormals, e.g. MXFP4's minimum scale.
                assert!(
                    a == b || (a.is_nan() && b.is_nan()) || (b.is_subnormal() && a == 0.0),
                    "format {format}, row {id}, value {j}: {a} != {b}"
                );
            }
        }

        // Distinct packed expert offsets, both shared and already expanded
        // token input, and mixed positive/negative activations.
        let rows = 2;
        let cols = 64usize.div_ceil(block) * block;
        let raw = all_cubecl_fixture(format, 2 * rows * cols / block, false);
        let raw = if format == 43 {
            raw.into_iter()
                .map(|v| if v & 127 == 127 { 1 } else { v })
                .collect()
        } else {
            raw
        };
        let shape = Shape::new([2, rows, cols]);
        let expected = packed_reference_f32(format, &raw, shape.clone());
        let weight = PackedWeight::from_gguf(&raw, shape, format, &device).unwrap();
        let x: Vec<f32> = (0..5 * cols)
            .map(|i| (i as i32 % 9 - 4) as f32 * 0.25)
            .collect();
        let input = Tensor::<2>::from_data(TensorData::new(x.clone(), [5, cols]), &device);
        let ids = Tensor::<2, Int>::from_data([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0]], &device);
        let routed = weight
            .routed_matmul(input.clone(), ids.clone(), false)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expanded_values: Vec<f32> = x
            .chunks_exact(cols)
            .flat_map(|row| row.iter().chain(row).copied())
            .collect();
        let expanded =
            Tensor::<2>::from_data(TensorData::new(expanded_values, [10, cols]), &device);
        let second = weight
            .routed_matmul(expanded, ids, true)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(routed, second, "routed layout {format}");
        let fixed = weight
            .matmul(input, 1)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for token in 0..5 {
            for choice in 0..2 {
                let expert = 1 ^ (token % 2) ^ choice;
                for row in 0..rows {
                    let base = (expert * rows + row) * cols;
                    let terms = expected[base..base + cols]
                        .iter()
                        .zip(&x[token * cols..(token + 1) * cols]);
                    let value: f64 = terms
                        .clone()
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let norm: f64 = terms
                        .map(|(&a, &b)| (f64::from(a) * f64::from(b)).abs())
                        .sum();
                    let gpu = routed[(token * 2 + choice) * rows + row];
                    let tol = 1e-5 * (1.0 + norm);
                    assert!(
                        (f64::from(gpu) - value).abs() <= tol,
                        "routed format {format}: {gpu} != {value}"
                    );
                    if expert == 1 {
                        let gpu = fixed[token * rows + row];
                        assert!(
                            (f64::from(gpu) - value).abs() <= tol,
                            "fixed format {format}: {gpu} != {value}"
                        );
                    }
                }
            }
        }
    }
}

fn all_cubecl_fixture(format: u32, blocks: usize, edge: bool) -> Vec<u8> {
    use crate::loader::tests::extra_fixture;
    let (_, bytes) = format_layout(format).unwrap();
    match format {
        0 => (0..blocks)
            .flat_map(|i| ((i as i32 % 19 - 9) as f32 / 8.0).to_le_bytes())
            .collect(),
        1 => (0..blocks)
            .flat_map(|i| half::f16::from_f32((i as i32 % 19 - 9) as f32 / 8.0).to_le_bytes())
            .collect(),
        8 => (0..blocks)
            .flat_map(|i| {
                half::f16::from_f32((i % 13 + 1) as f32 / 8.0)
                    .to_le_bytes()
                    .into_iter()
                    .chain((0..32).map(move |j| (i * 7 + j * 11) as u8))
            })
            .collect(),
        12 | 13 => {
            let data = quant_fixture(if format == 12 { 4 } else { 5 }).0;
            data.into_iter().cycle().take(blocks * bytes).collect()
        }
        14 | 16 | 18 | 22 | 23 | 29 => new_quant_fixture(format, bytes)
            .into_iter()
            .cycle()
            .take(blocks * bytes)
            .collect(),
        27 if edge => {
            let mut values = vec![
                0i64,
                1,
                -1,
                i64::MIN,
                i64::MAX,
                i32::MIN.into(),
                i32::MAX.into(),
            ];
            for exp in 24..63 {
                let base = 1i64 << exp;
                let half_ulp = 1i64 << (exp - 24);
                for v in [
                    base - 1,
                    base,
                    base + half_ulp - 1,
                    base + half_ulp,
                    base + half_ulp + 1,
                ] {
                    values.extend([v, -v]);
                }
            }
            values
                .into_iter()
                .cycle()
                .take(blocks)
                .flat_map(i64::to_le_bytes)
                .collect()
        }
        28 if edge => {
            let mut values = vec![
                0f64,
                -0.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                f64::MIN_POSITIVE,
                f64::from_bits(1),
                f64::MAX,
            ];
            for exp in [
                -151i32, -150, -149, -127, -126, -125, -1, 0, 1, 126, 127, 128,
            ] {
                let base = 2f64.powi(exp);
                let half_ulp = 2f64.powi(exp.max(-126) - 24);
                let midpoint = (base + half_ulp).to_bits();
                for v in [
                    base,
                    f64::from_bits(midpoint - 1),
                    f64::from_bits(midpoint),
                    f64::from_bits(midpoint + 1),
                ] {
                    values.extend([v, -v]);
                }
            }
            values
                .into_iter()
                .cycle()
                .take(blocks)
                .flat_map(f64::to_le_bytes)
                .collect()
        }
        28 => (0..blocks)
            .flat_map(|i| ((i as i32 % 31 - 15) as f64 / 16.0).to_le_bytes())
            .collect(),
        _ => extra_fixture(format, blocks),
    }
}

#[test]
#[ignore = "requires SIMD32 with tuned routed kernels enabled"]
fn simd32_routed_iq_matches_dequantized_reference() {
    assert!(!portable::force() && simd32::routed_iq::enabled());

    let device = Device::default();
    let (experts, rows, cols, selected) = (5, 71, 768, 3);
    for format in [16, 18, 23, 29] {
        let shape = Shape::new([experts, rows, cols]);
        let raw = all_cubecl_fixture(format, experts * rows * cols / 256, false);
        let decoded = floats(
            decode_tensor(
                &raw,
                shape.clone(),
                gguf_rs::GGMLType::try_from(format).unwrap(),
            )
            .unwrap(),
        );
        let packed = PackedWeight::from_gguf(&raw, shape, format, &device).unwrap();
        for tokens in [1, 2, 7, 32] {
            // Duplicates, skewed routes, tile tails, and invalid IDs. Expert
            // 2 receives many more than four routes in the grouped case.
            let route_ids: Vec<i32> = (0..tokens * selected)
                .map(|r| match r % 7 {
                    0 | 1 | 3 => 2,
                    2 => -1,
                    4 => 5,
                    5 => 0,
                    _ => 4,
                })
                .collect();
            let ids = Tensor::<2, Int>::from_data(
                TensorData::new(route_ids.clone(), [tokens, selected]),
                &device,
            );
            for expanded in [false, true] {
                let n = tokens * if expanded { selected } else { 1 };
                let values: Vec<f32> = (0..n * cols)
                    .map(|i| (((i * 17 + 7) % 97) as f32 - 48.) / 59.)
                    .collect();
                let x = Tensor::<2>::from_data(TensorData::new(values.clone(), [n, cols]), &device);
                let out = floats(packed.routed_matmul(x, ids.clone(), expanded).to_data());
                for (r, &expert) in route_ids.iter().enumerate() {
                    for row in 0..rows {
                        let got = out[r * rows + row];
                        if !(0..experts as i32).contains(&expert) {
                            assert!(got.is_nan(), "invalid expert {expert} returned {got}");
                            continue;
                        }
                        let x = if expanded { r } else { r / selected } * cols;
                        let w = (expert as usize * rows + row) * cols;
                        let (want, norm) = (0..cols).fold((0., 0.), |(sum, norm), j| {
                            let product = f64::from(values[x + j]) * f64::from(decoded[w + j]);
                            (sum + product, norm + product.abs())
                        });
                        assert!(
                            (f64::from(got) - want).abs() <= 4e-6 * norm + 1e-6,
                            "format {format}, route {r}, row {row}: {got} != {want}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires SIMD32 and the fused routed path"]
fn simd32_routed_swiglu_mixed_iq_matches_dequantized_reference() {
    assert!(!portable::force() && simd32::routed_iq::swiglu_enabled());
    let dev = Device::default();
    let (experts, rows, cols) = (5, 67, 768);
    let shape = Shape::new([experts, rows, cols]);
    let make = |format, reverse: bool| {
        let blocks = experts * rows * cols / 256;
        let mut raw = all_cubecl_fixture(format, blocks, false);
        if reverse {
            raw.rotate_left(format_layout(format).unwrap().1 * 2);
        }
        let dense = floats(
            decode_tensor(
                &raw,
                shape.clone(),
                gguf_rs::GGMLType::try_from(format).unwrap(),
            )
            .unwrap(),
        );
        (
            PackedWeight::from_gguf(&raw, shape.clone(), format, &dev).unwrap(),
            dense,
        )
    };
    for (g_fmt, u_fmt) in [(16, 18), (18, 29), (29, 16), (29, 29)] {
        let (gate, g) = make(g_fmt, false);
        let (up, u) = make(u_fmt, true);
        for tokens in [1, 17] {
            let values: Vec<_> = (0..tokens * cols)
                .map(|i| ((i * 37 % 89) as f32 - 44.) / 61.)
                .collect();
            let input =
                Tensor::<2>::from_data(TensorData::new(values.clone(), [tokens, cols]), &dev);
            let raw_ids: Vec<i32> = (0..tokens)
                .flat_map(|i| [3, 0, 3, -1, if i == 1 { 2 } else { 5 }])
                .collect();
            let ids =
                Tensor::<2, Int>::from_data(TensorData::new(raw_ids.clone(), [tokens, 5]), &dev);
            let result = floats(gate.routed_swiglu(&up, input, ids).to_data());
            for (route, expert) in raw_ids.into_iter().enumerate() {
                for row in 0..rows {
                    let got = f64::from(result[route * rows + row]);
                    if (0..experts as i32).contains(&expert) {
                        let start = (expert as usize * rows + row) * cols;
                        let input = route / 5 * cols;
                        let dot = |w: &[f32]| {
                            w[start..start + cols]
                                .iter()
                                .zip(&values[input..input + cols])
                                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                                .fold((0.0, 0.0), |(sum, norm), v| (sum + v, norm + v.abs()))
                        };
                        let (g, gn) = dot(&g);
                        let (u, un) = dot(&u);
                        let expected = g / (1.0 + (-g).exp()) * u;
                        assert!(
                            (got - expected).abs() <= 1e-5 * (1. + gn * un),
                            "gate {g_fmt} up {u_fmt} route {route} row {row}: {got} != {expected}"
                        );
                    } else {
                        assert!(got.is_nan(), "invalid ID in route {route}");
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires SIMD32 with BURN_GGUF_METAL_FP16_OPERANDS=1"]
fn simd32_fp16_matrix_operands_match_rounded_cpu_reference() {
    assert!(simd32::fp16_operands() && !portable::force());
    let dev = Device::default();
    let (rows, cols, tokens) = (35, 768, 17);
    let elements: Vec<_> = (0..tokens * cols)
        .map(|i| ((i * 17 % 157) as f32 - 78.) / 91.)
        .collect();
    let x = Tensor::<2>::from_data(TensorData::new(elements.clone(), [tokens, cols]), &dev);
    let rounded = |v: f32| half::f16::from_f32(v).to_f32();
    for (format, block_bytes) in [(12, 144), (13, 176), (16, 66), (18, 98), (29, 56)] {
        let routed = format >= 16;
        let experts = if routed { 3 } else { 1 };
        let shape = if routed {
            Shape::new([experts, rows, cols])
        } else {
            Shape::new([rows, cols])
        };
        let mut raw = vec![0u8; experts * rows * cols / 256 * block_bytes];
        let mut rng = 0x541ce6d3u32;
        for (i, block) in raw.chunks_exact_mut(block_bytes).enumerate() {
            for byte in block.iter_mut() {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                *byte = rng as u8;
            }
            let scale = half::f16::from_f32((1 + i % 9) as f32 * 0.0007).to_bits();
            if format == 29 {
                for j in 0..4 {
                    let pos = 48 + 2 * j + 1;
                    block[pos] = (block[pos] & 15) | (((scale >> (j * 4)) as u8 & 15) << 4);
                }
            } else {
                block[..2].copy_from_slice(&scale.to_le_bytes());
                if !routed {
                    block[2..4].copy_from_slice(&half::f16::from_f32(0.0035).to_le_bytes());
                }
            }
        }
        let wt = PackedWeight::from_gguf(&raw, shape.clone(), format, &dev).unwrap();
        let dense = floats(
            decode_tensor(&raw, shape, gguf_rs::GGMLType::try_from(format).unwrap()).unwrap(),
        );
        let choices: Vec<i32> = (0..tokens).map(|i| if i < 2 { 1 } else { 2 }).collect();
        let out = if routed {
            let ids =
                Tensor::<2, Int>::from_data(TensorData::new(choices.clone(), [tokens, 1]), &dev);
            floats(wt.routed_matmul(x.clone(), ids.clone(), false).to_data())
        } else {
            floats(wt.matmul(x.clone(), 0).to_data())
        };
        let mut distinct = false;
        for i in 0..tokens {
            // Two routes to expert 1 stay on the FP32 vector path.
            let half_path = !routed || i >= 2;
            let expert = if routed { choices[i] as usize } else { 0 };
            for row in 0..rows {
                let mut sum = 0.0f64;
                let mut norm = 0.0f64;
                let mut unrounded = 0.0f64;
                for k in 0..cols {
                    let a = elements[i * cols + k];
                    let b = dense[(expert * rows + row) * cols + k];
                    let p = if half_path {
                        f64::from(rounded(a)) * f64::from(rounded(b))
                    } else {
                        f64::from(a) * f64::from(b)
                    };
                    norm += p.abs();
                    sum += p;
                    unrounded += f64::from(a) * f64::from(b);
                }
                let actual = f64::from(out[i * rows + row]);
                let tol = 7e-6 * norm + 1e-6;
                assert!(
                    (actual - sum).abs() <= tol,
                    "format {format}, row {row} token {i}: {actual} != {sum} (tol {tol})"
                );
                distinct |= half_path && (actual - unrounded).abs() > 2.0 * tol;
            }
        }
        assert!(
            distinct,
            "format {format} did not exercise FP16 operand rounding"
        );
    }
}

/// First-order FP32 adjoints for every packed GGUF format, checked against
/// decoded host weights rather than against another GPU kernel.
#[test]
#[ignore = "requires CubeCL"]
fn packed_autograd_all_gguf_formats() {
    fn check(actual: f32, terms: impl Iterator<Item = f64>, label: impl std::fmt::Display) {
        let (expected, norm) = terms.fold((0.0, 0.0), |(sum, norm), v| (sum + v, norm + v.abs()));
        assert!(
            actual.is_finite() && (f64::from(actual) - expected).abs() <= 4e-6 * norm + 1e-6,
            "{label}: actual {actual}, expected {expected}, reduction norm {norm}"
        );
    }

    let device = Device::default().autodiff();
    let mut trained = Vec::new();
    for format in (0..44).filter(|&kind| format_layout(kind).is_ok()) {
        let (block, _) = format_layout(format).unwrap();
        let (n, k) = (7, (137usize.div_ceil(block) + 1) * block);
        let mut raw = all_cubecl_fixture(format, 2 * n * k / block, false);
        if format == 43 {
            // F8 E4M3 includes two NaN bit patterns. Build a finite fixture
            // for the differentiable linear map.
            for byte in &mut raw {
                if *byte & 127 == 127 {
                    *byte = 1;
                }
            }
        }
        let frozen = PackedWeight::from_gguf(&raw, Shape::new([2, n, k]), format, &device).unwrap();
        let decoded = packed_reference_f32(format, &raw, Shape::new([2, n, k]));

        for m in [3, 11] {
            let w = frozen.clone().require_grad();
            let input: Vec<f32> = (0..m * k)
                .map(|i| ((i * 17 % 31) as f32 - 15.) / 17.)
                .collect();
            let dy: Vec<f32> = (0..m * n)
                .map(|i| ((i * 13 % 23) as f32 - 11.) / 13.)
                .collect();
            let x = Tensor::<2>::from_data(TensorData::new(input.clone(), [m, k]), &device)
                .require_grad();
            let grad_output = Tensor::<2>::from_data(TensorData::new(dy.clone(), [m, n]), &device);
            let mut grads = (w.matmul(x.clone(), 1) * grad_output).sum().backward();
            let dx = floats(x.grad_remove(&mut grads).unwrap().to_data());
            let dw = w.grad_remove(&mut grads).unwrap();
            assert_eq!(dw.dims(), [2, n, k]);
            let dw = floats(dw.to_data());
            assert!(dw[..n * k].iter().all(|&value| value == 0.0));
            for t in 0..m {
                for c in 0..k {
                    check(
                        dx[t * k + c],
                        (0..n).map(|r| {
                            f64::from(dy[t * n + r]) * f64::from(decoded[(n + r) * k + c])
                        }),
                        format_args!("format {format}, m={m}, dx[{t},{c}]"),
                    );
                }
            }
            for r in 0..n {
                for c in 0..k {
                    check(
                        dw[(n + r) * k + c],
                        (0..m).map(|t| f64::from(dy[t * n + r]) * f64::from(input[t * k + c])),
                        format_args!("format {format}, m={m}, dw[{r},{c}]"),
                    );
                }
            }
            assert!(w.grad_remove(&mut grads).is_none());
        }

        // Input-only backward with frozen weights and a transposed input
        // exercises a separate tape registration and noncontiguous operand.
        let x = Tensor::<2>::zeros([k, 2], &device)
            .transpose()
            .require_grad();
        let grads = frozen.matmul(x.clone(), 1).sum().backward();
        let dx = floats(x.grad(&grads).unwrap().to_data());
        assert!(frozen.grad(&grads).is_none());
        for t in 0..2 {
            for c in 0..k {
                check(
                    dx[t * k + c],
                    (0..n).map(|r| f64::from(decoded[(n + r) * k + c])),
                    format_args!("format {format}, frozen dx[{t},{c}]"),
                );
            }
        }

        // Repeated embedding IDs exercise scatter-add and accumulation with
        // the tied output head's dense coordinate gradient.
        let w = PackedWeight::from_gguf(&raw[..raw.len() / 2], Shape::new([n, k]), format, &device)
            .unwrap()
            .require_grad();
        let ids = [2, 2, 5];
        let embedded = w
            .embedding(Tensor::<2, Int>::from_data([ids], &device))
            .reshape([3, k]);
        let grads = w.matmul(embedded, 0).sum().backward();
        let dw = floats(w.grad(&grads).unwrap().to_data());
        for r in 0..n {
            for c in 0..k {
                check(
                    dw[r * k + c],
                    ids.into_iter()
                        .map(|id| f64::from(decoded[id as usize * k + c]))
                        .chain(
                            ids.into_iter()
                                .filter(|&id| id as usize == r)
                                .flat_map(|_| (0..n).map(|row| f64::from(decoded[row * k + c]))),
                        ),
                    format_args!("format {format}, tied embedding/head dw[{r},{c}]"),
                );
            }
        }
        assert_eq!(
            frozen.storage.clone().to_data().try_to_vec::<u8>().unwrap(),
            raw,
            "format {format}: packed weights changed during backward"
        );
        trained.push(format);
        eprintln!("format {format}: input, expert, and tied embedding gradients verified");
    }
    assert_eq!(
        trained,
        [
            0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
            26, 27, 28, 29, 30, 34, 35, 39, 40, 41, 42, 43
        ]
    );
}

#[test]
#[ignore = "requires a CubeCL device"]
fn q4_decode_and_mixer_match_host() {
    let device = Device::default();
    // The four-row mixer needs 40 KiB of shared storage. Smaller devices
    // exercise the ordinary projection with the same packed weights.
    for (rows, cols) in [(256, 320), (4, 10240)] {
        let mut raw = vec![];
        let mut expected = vec![0.0f32; rows];
        let x = (0..cols)
            .map(|i| ((i % 13) as f32 - 6.0) / 8.0)
            .collect::<Vec<_>>();
        for (r, y) in expected.iter_mut().enumerate() {
            for block in 0..cols / 32 {
                raw.extend(half::f16::from_f32(0.125).to_le_bytes());
                for i in 0..16 {
                    let code = (r * 19 + block * 7 + i * 13) as u8;
                    raw.push(code);
                    let j = block * 32 + i;
                    *y += 0.125
                        * ((f32::from(code & 15) - 8.0) * x[j]
                            + (f32::from(code >> 4) - 8.0) * x[j + 16]);
                }
            }
        }
        let w = PackedWeight::from_gguf(
            &raw,
            Shape::new([rows, cols]),
            gguf_rs::GGMLType::Q4_0 as u32,
            &device,
        )
        .unwrap();
        let x = Tensor::<2>::from_data(TensorData::new(x, [1, cols]), &device);
        assert_eq!(floats(w.matmul(x, 0).into_data()), expected);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn paired_q8_decode_matches_individual_cuda() {
    let device = Device::cuda(0);
    for (cols, rows, other) in [(8192usize, 256usize, 4usize), (2048, 256, 1), (384, 7, 3)] {
        let make = |n: usize, seed: usize| {
            let mut raw = vec![0u8; n * cols / 32 * 34];
            for (i, block) in raw.chunks_exact_mut(34).enumerate() {
                block[..2]
                    .copy_from_slice(&half::f16::from_f32((i % 7 + 1) as f32 / 256.).to_le_bytes());
                for (j, q) in block[2..].iter_mut().enumerate() {
                    *q = (seed + i * 23 + j * 47) as u8;
                }
            }
            PackedWeight::from_gguf(&raw, Shape::new([n, cols]), 8, &device)
                .unwrap()
                .with_typed_kernels(TensorCoreMode::Prefill)
        };
        let left = make(rows, 17);
        let right = make(other, 123);
        let input = Tensor::<2>::from_data(
            TensorData::new(
                (0..cols)
                    .map(|i| (i % 31) as f32 / 16. - 1.)
                    .collect::<Vec<_>>(),
                [1, cols],
            ),
            &device,
        );
        let (a, b) = left.decode_pair(&right, input.clone());
        for (actual, weight) in [(a, left), (b, right)] {
            assert_eq!(
                floats(actual.into_data()),
                floats(weight.matmul(input.clone(), 0).into_data())
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn q4_0_routed_decode_and_prefill_match_host_cuda() {
    check_q4_routes(TensorCoreMode::Prefill);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA INT8 tensor cores"]
fn q4_0_routed_int8_matches_block_reference_cuda() {
    check_q4_routes(TensorCoreMode::QuantizedPrefill);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA INT8 tensor cores"]
fn q4_0_int8_qwen4_route_groups_cuda() {
    let device = Device::cuda(0);
    // Every expert has a distinct constant weight. Exercise a hot expert
    // spanning many groups as well as partially filled groups.
    let mut raw = Vec::new();
    for expert in 0..256 {
        let scale = half::f16::from_f32((expert + 1) as f32 / 256.);
        for _ in 0..16 * 8 {
            raw.extend_from_slice(&scale.to_le_bytes());
            raw.extend_from_slice(&[0x99; 16]);
        }
    }
    let weight = PackedWeight::from_gguf(
        &raw,
        Shape::new([256, 16, 256]),
        gguf_rs::GGMLType::Q4_0 as u32,
        &device,
    )
    .unwrap()
    .with_typed_kernels(TensorCoreMode::QuantizedPrefill);
    for tokens in [512, 513] {
        let routes: Vec<i32> = (0..tokens * 8)
            .map(|i| if i % 8 == 0 { 0 } else { (1 + i % 255) as i32 })
            .collect();
        let ids = Tensor::from_data(TensorData::new(routes.clone(), [tokens, 8]), &device);
        let input = Tensor::ones([tokens, 256], &device);
        let output = floats(weight.routed_matmul(input, ids, false).into_data());
        assert_eq!(output.len(), routes.len() * 16);
        for (row, expert) in output.chunks_exact(16).zip(routes) {
            assert!(row.iter().all(|v| (*v - (expert + 1) as f32).abs() < 1e-4));
        }
    }
}

#[cfg(feature = "cuda")]
fn check_q4_routes(mode: TensorCoreMode) {
    let device = Device::cuda(0);
    let rows = 12;
    let experts = 4;
    for (cols, expanded) in [(2048usize, false), (512, true)] {
        let mut raw = vec![0u8; experts * rows * cols / 32 * 18];
        for (i, block) in raw.chunks_exact_mut(18).enumerate() {
            let scale = (i % 13 + 1) as f32 / if i % 3 == 0 { -256. } else { 256. };
            block[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
            for (j, byte) in block[2..].iter_mut().enumerate() {
                *byte = (i * 17 + j * 29) as u8;
            }
        }
        let shape = Shape::new([experts, rows, cols]);
        let dense = floats(decode_tensor(&raw, shape.clone(), gguf_rs::GGMLType::Q4_0).unwrap());
        let weights = PackedWeight::from_gguf(&raw, shape, gguf_rs::GGMLType::Q4_0 as u32, &device)
            .unwrap()
            .with_typed_kernels(mode);
        // Multiple groups for expert 3, a partial group, repeated IDs
        // and invalid IDs exercise both input layouts and the scatter.
        let routes = [
            3i32, 0, 3, -1, 1, 3, 4, 3, 3, 0, 1, 3, 3, 3, 3, 3, 3, -2, 0, 0,
        ];
        let routes = routes.repeat(26);
        for tokens in [1, 2, 5, 25, 129] {
            let routes = &routes[..tokens * 4];
            let n = if expanded { routes.len() } else { tokens };
            let values: Vec<_> = (0..n * cols)
                .map(|i| ((i * 19 % 31) as f32 - 15.) / 16.)
                .collect();
            let x = Tensor::from_data(TensorData::new(values.clone(), [n, cols]), &device);
            let ids = Tensor::from_data(TensorData::new(routes.to_vec(), [tokens, 4]), &device);
            let result = floats(weights.routed_matmul(x, ids, expanded).into_data());
            let mut values = values;
            if mode == TensorCoreMode::QuantizedPrefill && tokens > 1 {
                for block in values.chunks_exact_mut(32) {
                    let scale = block.iter().map(|v| v.abs()).fold(0f32, f32::max) / 127.;
                    for v in block {
                        *v = (*v / scale).round_ties_even() * scale;
                    }
                }
            }
            for (r, &id) in routes.iter().enumerate() {
                for row in 0..rows {
                    let y = result[r * rows + row];
                    if id < 0 || id as usize >= experts {
                        assert!(y.is_nan());
                        continue;
                    }
                    let w = (id as usize * rows + row) * cols;
                    let offset = if expanded { r * cols } else { r / 4 * cols };
                    let expected: f32 = (0..cols).map(|i| dense[w + i] * values[offset + i]).sum();
                    if mode == TensorCoreMode::QuantizedPrefill && tokens > 1 {
                        assert!(
                            (y - expected).abs() < 0.0001,
                            "{y} vs {expected} at {r},{row}"
                        );
                    } else {
                        assert_eq!(y, expected);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires FP8 tensor cores"]
fn q8_0_fp8_dense_prefill_matches_exact_rows_cuda() {
    let device = Device::cuda(0);
    let DispatchDevice::Cube(cube) = device.as_dispatch() else {
        unreachable!()
    };
    if !typed::fp8::supports(&cube.client(), 256) {
        return;
    }
    // Use exact E4M3 ratios with varying signs and a zero weight row.
    let mut raw = vec![0u8; 65 * 8 * 34];
    for (i, block) in raw.chunks_exact_mut(34).enumerate() {
        let row = i / 8;
        let scale = if row == 0 {
            0.
        } else {
            (row % 5 + 1) as f32 / 128.
        };
        block[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
        for (j, v) in block[2..].iter_mut().enumerate() {
            *v = ([0i8, 32, -64, 16, -8][(j + i) % 5]) as u8;
        }
    }
    let load = |mode| {
        PackedWeight::from_gguf(&raw, Shape::new([65, 256]), 8, &device)
            .unwrap()
            .with_typed_kernels(mode)
    };
    let fast = load(TensorCoreMode::Fp8Prefill);
    let reference = load(TensorCoreMode::Prefill);
    assert!(fast.prefill_fp8(65, &device).is_some());
    // One-hot inputs isolate every cached weight, independently of
    // accumulation rounding. Compare them directly with the GGUF decoder.
    let dense =
        floats(decode_tensor(&raw, Shape::new([65, 256]), gguf_rs::GGMLType::Q8_0).unwrap());
    let identity = Tensor::<2>::eye(256, &device);
    // Narrow Ada tiles include a partial output tile for HC injection.
    for rows in [4usize, 32, 65, 256] {
        let data = raw.repeat(rows.div_ceil(65));
        let shape = Shape::new([rows, 256]);
        let data = &data[..rows * 8 * 34];
        let weight = PackedWeight::from_gguf(data, shape.clone(), 8, &device)
            .unwrap()
            .with_typed_kernels(TensorCoreMode::Fp8Prefill);
        let recovered = floats(weight.matmul(identity.clone(), 0).transpose().into_data());
        let expected = floats(decode_tensor(data, shape, gguf_rs::GGMLType::Q8_0).unwrap());
        assert_eq!(recovered.len(), expected.len());
        for (a, b) in recovered.iter().zip(expected) {
            assert!((a - b).abs() < 1e-6, "rows={rows}: {a} vs {b}");
        }
    }
    for n in [1, 63, 65] {
        let values = (0..n * 256)
            .map(|i| [0f32, 0.25, -1., 0.5, -0.125, 1., 0.][i % 7])
            .collect::<Vec<_>>();
        let x = Tensor::from_data(TensorData::new(values.clone(), [n, 256]), &device);
        let actual = floats(fast.matmul(x.clone(), 0).into_data());
        let expected = floats(reference.matmul(x, 0).into_data());
        if n < 64 {
            assert_eq!(actual, expected);
            continue;
        }
        // Use the same magnitude-relative MMA error bound as the FP8
        // kernel reference test, including cancellation near zero.
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            let magnitude: f32 = (0..256)
                .map(|k| (values[(i / 65) * 256 + k] * dense[(i % 65) * 256 + k]).abs())
                .sum();
            assert!((a - b).abs() <= 1e-3 * magnitude + 1e-6, "{a} vs {b}");
        }
    }
}
