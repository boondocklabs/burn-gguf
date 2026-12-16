use super::finish_upload;
use burn_gguf::{
    GgufLoader, PackedWeight,
    burn::tensor::{Device, Int, Shape, Tensor, TensorData},
};
use criterion::{BenchmarkGroup, BenchmarkId, Criterion, Throughput, measurement::WallTime};
use std::hint::black_box;

pub(super) fn gpu_case(
    group: &mut BenchmarkGroup<'_, WallTime>,
    loader: &GgufLoader,
    device: &Device,
    name: &str,
    n: usize,
) {
    let w = loader.tensor_gpu(name, device).unwrap();
    let [experts, _, cols] = w.shape();
    let x = Tensor::<2>::from_data(
        TensorData::new(
            (0..n * cols)
                .map(|i| ((i * 17 + 11) % 101) as f32 / 53. - 50. / 53.)
                .collect::<Vec<_>>(),
            [n, cols],
        ),
        device,
    );
    let top_k = experts.min(8);
    let route = (experts > 1).then(|| {
        Tensor::<2, Int>::from_data(
            TensorData::new(
                (0..n * top_k)
                    .map(|i| ((i * 13 + 7) % experts) as i32)
                    .collect::<Vec<_>>(),
                [n, top_k],
            ),
            device,
        )
    });
    if let Some(route) = &route {
        measure_projection(group, device, name, n, || {
            w.routed_matmul(x.clone(), route.clone(), false)
        });
    } else {
        measure_projection(group, device, name, n, || w.matmul(x.clone(), 0));
    }
}

// Small, deterministic packed-expert fixtures also run on CUDA. Mix a
// distributed route schedule with a hot subset to exercise both dispatches.
pub(super) fn routed_fixture(c: &mut Criterion, device: &Device) {
    let mut group = c.benchmark_group("gpu/synthetic_routed");
    let (experts, rows, cols, selected) = (24usize, 192, 512, 4);
    let mut weights = Vec::new();
    for (name, kind, size) in [("iq2_xxs", 16, 66), ("iq3_xxs", 18, 98), ("iq1_m", 29, 56)] {
        let raw: Vec<u8> = (0..experts * rows * cols / 256)
            .flat_map(|i| {
                let mut block = [0u8; 98];
                for (j, b) in block[..size].iter_mut().enumerate() {
                    *b = (i * 19 + j * 31 + i / 11) as u8;
                }
                let scale = half::f16::from_f32(0.0125).to_bits();
                if kind == 29 {
                    for j in 0..4 {
                        let pos = 48 + 2 * j + 1;
                        block[pos] = (block[pos] & 15) | (((scale >> (j * 4)) as u8 & 15) << 4);
                    }
                } else {
                    block[..2].copy_from_slice(&scale.to_le_bytes());
                }
                block.into_iter().take(size)
            })
            .collect();
        weights.push((
            name,
            PackedWeight::from_gguf(&raw, Shape::new([experts, rows, cols]), kind, device).unwrap(),
        ));
    }
    for n in [1usize, 32, 64] {
        let input = Tensor::<2>::from_data(
            TensorData::new(
                (0..n * cols)
                    .map(|i| (i as f32 % 37. - 18.) / 23.)
                    .collect::<Vec<_>>(),
                [n, cols],
            ),
            device,
        );
        for (layout, active) in [("distributed", experts), ("concentrated", 8)] {
            let ids = Tensor::<2, Int>::from_data(
                TensorData::new(
                    (0..n * selected)
                        .map(|i| ((i * 5 + i / selected) % active) as i32)
                        .collect::<Vec<_>>(),
                    [n, selected],
                ),
                device,
            );
            for (name, weight) in &weights {
                measure_projection(&mut group, device, &format!("{name}/{layout}"), n, || {
                    weight.routed_matmul(input.clone(), ids.clone(), false)
                });
            }
            if n == 1 && layout == "distributed" {
                measure_projection(&mut group, device, "swiglu_mixed_iq", n, || {
                    weights[0]
                        .1
                        .routed_swiglu(&weights[2].1, input.clone(), ids.clone())
                });
            }
        }
    }
    group.finish();
}

// Generated ~0.6-0.8 MiB dense projection payloads. Exercise the
// packed K tile loader independently from attention, routers and tokenizers.
pub(super) fn k_projection_fixture(c: &mut Criterion, device: &Device) {
    let mut group = c.benchmark_group("gpu/synthetic_k_projection");
    let (rows, cols) = (512, 2048);
    for (name, format, bytes) in [("q4_k", 12, 144), ("q5_k", 13, 176)] {
        let mut raw = vec![0u8; rows * cols / 256 * bytes];
        let mut rng = 0xe8e2_4a69u32;
        for block in raw.chunks_exact_mut(bytes) {
            for byte in block.iter_mut() {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                *byte = rng as u8;
            }
            block[..2].copy_from_slice(&half::f16::from_f32(0.001).to_le_bytes());
            block[2..4].copy_from_slice(&half::f16::from_f32(0.0005).to_le_bytes());
        }
        let w = PackedWeight::from_gguf(&raw, Shape::new([rows, cols]), format, device).unwrap();
        for tokens in [1, 32, 64] {
            let x = Tensor::<2>::from_data(
                TensorData::new(
                    (0..tokens * cols)
                        .map(|i| ((i * 43 + i / cols * 17) % 101) as f32 / 63. - 0.8)
                        .collect::<Vec<_>>(),
                    [tokens, cols],
                ),
                device,
            );
            measure_projection(&mut group, device, name, tokens, || w.matmul(x.clone(), 0));
        }
    }
    group.finish();
}

pub(super) fn measure_projection<const D: usize>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    device: &Device,
    name: &str,
    n: usize,
    project: impl Fn() -> Tensor<D>,
) {
    measure_projection_batch(group, device, name, n, 1, project)
}

fn measure_projection_batch<const D: usize>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    device: &Device,
    name: &str,
    n: usize,
    batch: usize,
    project: impl Fn() -> Tensor<D>,
) {
    group.throughput(Throughput::Elements((n * batch) as u64));
    group.bench_function(BenchmarkId::new(name, n), |b| {
        assert!(
            project()
                .try_to_data()
                .unwrap()
                .try_to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|x| x.is_finite())
        );
        finish_upload(device);
        if batch == 1 {
            b.iter(|| {
                let output = project();
                device.sync().unwrap();
                black_box(output)
            });
        } else {
            b.iter(|| {
                let outputs = (0..batch).map(|_| project()).collect::<Vec<_>>();
                device.sync().unwrap();
                // An independent burst of launches shares one fence. Keep
                // every output alive until that fence settles.
                black_box(outputs)
            });
        }
    });
}

/// Heavier but checkpoint-free tile comparisons. At most ~6.2 MiB per
/// packed weight; one schedule concentrates routes, the other spreads them.
pub(super) fn iq_tiles(c: &mut Criterion, device: &Device) {
    let batch = std::env::var("BURN_GGUF_BENCH_IQ_BURST")
        .map_or(1usize, |s| s.parse().expect("valid IQ burst size"));
    assert!((1..=16).contains(&batch));
    let mut group = c.benchmark_group(if batch == 1 {
        "gpu/iq_tiles".into()
    } else {
        format!("gpu/iq_tiles_burst{batch}")
    });
    for (shape, rows, cols, experts) in [("medium", 256, 1024, 32), ("large", 512, 2048, 16)] {
        let formats = [
            ("iq1_m", 29u32, 56),
            ("iq2_xxs", 16, 66),
            ("iq3_xxs", 18, 98),
        ];
        let weights: Vec<_> = formats
            .iter()
            .map(|&(_, format, bytes)| {
                let raw = super::packed::payload(format, experts * rows * cols / 256, bytes);
                PackedWeight::from_gguf(&raw, Shape::new([experts, rows, cols]), format, device)
                    .unwrap()
            })
            .collect();
        let input = |n| {
            Tensor::<2>::from_data(
                TensorData::new(
                    (0..n * cols)
                        .map(|i| ((i * 43 + i / cols * 17) % 101) as f32 / 63. - 0.8)
                        .collect::<Vec<_>>(),
                    [n, cols],
                ),
                device,
            )
        };
        let ids = |n, active| {
            Tensor::<2, Int>::from_data(
                TensorData::new(
                    (0..n * 4)
                        .map(|i| ((i / 4 * 3 + (i % 4) * 5) % active) as i32)
                        .collect::<Vec<_>>(),
                    [n, 4],
                ),
                device,
            )
        };
        let x1 = input(1);
        let x4 = input(4);
        let id = ids(1, experts);
        for (i, &(name, _, _)) in formats.iter().enumerate() {
            let weight = &weights[i];
            let prefix = format!("{shape}/{name}");
            measure_projection_batch(
                &mut group,
                device,
                &format!("{prefix}/vector"),
                1,
                batch,
                || weight.routed_matmul(x1.clone(), id.clone(), false),
            );
            measure_projection_batch(
                &mut group,
                device,
                &format!("{prefix}/vector_expanded"),
                1,
                batch,
                || weight.routed_matmul(x4.clone(), id.clone(), true),
            );
            measure_projection_batch(
                &mut group,
                device,
                &format!("{prefix}/swiglu"),
                1,
                batch,
                || weight.routed_swiglu(&weights[(i + 1) % 3], x1.clone(), id.clone()),
            );
            for n in [16, 64, 128] {
                let x = input(n);
                for (mode, active) in [("distributed", experts), ("concentrated", experts / 4)] {
                    let route = ids(n, active);
                    measure_projection_batch(
                        &mut group,
                        device,
                        &format!("{prefix}/prefill_{mode}"),
                        n,
                        batch,
                        || weight.routed_matmul(x.clone(), route.clone(), false),
                    );
                    measure_projection_batch(
                        &mut group,
                        device,
                        &format!("{prefix}/swiglu_{mode}"),
                        n,
                        batch,
                        || weight.routed_swiglu(&weights[(i + 1) % 3], x.clone(), route.clone()),
                    );
                }
            }
        }
    }
    group.finish();
}
