//! Small legal GGUF blocks for every supported on-disk type. No checkpoints.
use super::kernels::measure_projection;
use burn_gguf::{
    PackedWeight,
    burn::tensor::{Device, Int, Shape, Tensor, TensorData},
};
use criterion::{Criterion, Throughput};
use gguf_rs::GGMLType;
use std::hint::black_box;

pub(super) fn payload(format: u32, n: usize, bytes: usize) -> Vec<u8> {
    let mut raw = vec![0u8; n * bytes];
    let mut rng = 0x47b6c44cu32;
    for (i, b) in raw.chunks_exact_mut(bytes).enumerate() {
        for v in b.iter_mut() {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            *v = rng as u8;
        }
        let v = (rng as i32 % 97) as f32 / 79.;
        let scale = half::f16::from_f32((1 + i % 9) as f32 * 0.0015);
        let d = scale.to_le_bytes();
        match format {
            0 => b.copy_from_slice(&v.to_le_bytes()),
            1 => b.copy_from_slice(&half::f16::from_f32(v).to_le_bytes()),
            24 => b.copy_from_slice(&((rng as i8) / 8).to_le_bytes()),
            25 => b.copy_from_slice(&((rng as i16) / 512).to_le_bytes()),
            26 => b.copy_from_slice(&((rng as i32) / 65536).to_le_bytes()),
            27 => b.copy_from_slice(&i64::from(rng as i32).to_le_bytes()),
            28 => b.copy_from_slice(&f64::from(v).to_le_bytes()),
            30 => b.copy_from_slice(&half::bf16::from_f32(v).to_le_bytes()),
            2 | 6 | 8 | 16..=23 | 41 | 42 => b[..2].copy_from_slice(&d),
            3 | 7 | 12 | 13 => {
                b[..2].copy_from_slice(&d);
                b[2..4].copy_from_slice(&d);
            }
            9 => {
                b[..2].copy_from_slice(&d);
                let sum = b[4..].iter().map(|&q| i32::from(q as i8)).sum::<i32>();
                b[2..4].copy_from_slice(
                    &half::f16::from_f32(sum as f32 * scale.to_f32()).to_le_bytes(),
                );
            }
            10 => {
                b[80..82].copy_from_slice(&d);
                b[82..84].copy_from_slice(&d);
            }
            11 => b[108..110].copy_from_slice(&d),
            14 => b[208..210].copy_from_slice(&d),
            15 => {
                b[..4].copy_from_slice(&scale.to_f32().to_le_bytes());
                for g in 0..16 {
                    let p = 4 + g * 16;
                    let sum = b[p..p + 16]
                        .iter()
                        .map(|&q| i16::from(q as i8))
                        .sum::<i16>();
                    b[260 + 2 * g..262 + 2 * g].copy_from_slice(&sum.to_le_bytes());
                }
            }
            29 => {
                for j in 0..4 {
                    let pos = 49 + j * 2;
                    b[pos] = (b[pos] & 15) | (((scale.to_bits() >> (j * 4)) as u8 & 15) << 4);
                }
            }
            34 => b[52..54].copy_from_slice(&d),
            35 => b[64..66].copy_from_slice(&d),
            39 => b[0] = 119 + (i % 9) as u8,
            40 => {
                for (j, e) in b[..4].iter_mut().enumerate() {
                    *e = 32 + ((i + j) % 16) as u8;
                }
            }
            43 => b[0] &= 0xef, // Stay away from the E4M3 NaN codes.
            _ => unreachable!("unhandled fixture type {format}"),
        }
    }
    raw
}

fn activation(tokens: usize, cols: usize, device: &Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(
            (0..tokens * cols)
                .map(|i| ((i * 13 + i / cols * 37) % 107) as f32 / 67. - 0.8)
                .collect::<Vec<_>>(),
            [tokens, cols],
        ),
        device,
    )
}

pub(super) fn bench(c: &mut Criterion, device: &Device) {
    let (rows, cols, experts, routes, top_k) = (96usize, 512, 5, 16, 3);
    let x1 = activation(1, cols, device);
    let x32 = activation(32, cols, device);
    let x128 = activation(128, cols, device);
    let x_routes = activation(routes, cols, device);
    let x_expanded = activation(routes * top_k, cols, device);
    let x_single_expanded = activation(top_k, cols, device);
    let ids = Tensor::<2, Int>::from_data(
        TensorData::new(
            (0..routes * top_k)
                .map(|i| ((i / top_k + 2 * (i % top_k)) % experts) as i32)
                .collect::<Vec<_>>(),
            [routes, top_k],
        ),
        device,
    );
    let single_ids = ids.clone().slice([0..1, 0..top_k]);
    let vocabulary = Tensor::<2, Int>::from_data(
        TensorData::new(
            (0..32).map(|i| i * 19 % rows as i32).collect::<Vec<_>>(),
            [1, 32],
        ),
        device,
    );
    let mut count = 0;
    for format in 0..GGMLType::Count as u32 {
        let Ok(kind) = GGMLType::try_from(format) else {
            continue;
        };
        let Some((block, bytes)) = kind.block_layout() else {
            continue;
        };
        count += 1;
        let raw = payload(format, experts * rows * cols / block, bytes);
        let w = PackedWeight::from_gguf(
            &raw[..rows * cols / block * bytes],
            Shape::new([rows, cols]),
            format,
            device,
        )
        .unwrap_or_else(|e| panic!("{kind} projection: {e}"));
        let experts_w =
            PackedWeight::from_gguf(&raw, Shape::new([experts, rows, cols]), format, device)
                .unwrap_or_else(|e| panic!("{kind} routing: {e}"));
        let mut group = c.benchmark_group(format!(
            "gpu/packed_kernels/{}",
            kind.to_string().to_ascii_lowercase()
        ));
        for (batch, a) in [(1, &x1), (32, &x32), (128, &x128)] {
            measure_projection(&mut group, device, "projection", batch, || {
                w.matmul(a.clone(), 0)
            });
        }
        measure_projection(&mut group, device, "embedding", 32, || {
            w.embedding(vocabulary.clone())
        });
        measure_projection(&mut group, device, "routed_shared", 1, || {
            experts_w.routed_matmul(x1.clone(), single_ids.clone(), false)
        });
        measure_projection(&mut group, device, "routed_expanded", 1, || {
            experts_w.routed_matmul(x_single_expanded.clone(), single_ids.clone(), true)
        });
        measure_projection(&mut group, device, "routed_shared", routes, || {
            experts_w.routed_matmul(x_routes.clone(), ids.clone(), false)
        });
        measure_projection(&mut group, device, "routed_expanded", routes, || {
            experts_w.routed_matmul(x_expanded.clone(), ids.clone(), true)
        });
        measure_projection(&mut group, device, "routed_swiglu", 1, || {
            experts_w.routed_swiglu(&experts_w, x1.clone(), single_ids.clone())
        });
        if PackedWeight::supports_gradients(device) {
            if matches!(format, 8 | 12 | 13 | 14 | 16 | 18 | 22 | 23 | 29) {
                let q8 = w.clone().with_q8_activations(true);
                measure_projection(&mut group, device, "projection_q8_activations", 32, || {
                    q8.matmul(x32.clone(), 0)
                });
            }
            group.throughput(Throughput::Elements(32));
            group.bench_function("autograd_projection", |b| {
                let ad = device.clone().autodiff();
                let weights = w.clone().require_grad();
                let x = activation(32, cols, &ad).require_grad();
                let op = || {
                    let gradients = weights.matmul(x.clone(), 0).sum().backward();
                    (
                        x.grad(&gradients).unwrap(),
                        weights.grad(&gradients).unwrap(),
                    )
                };
                let (dx, dw) = op();
                finite(dx);
                finite(dw);
                b.iter(|| {
                    let result = op();
                    device.sync().unwrap();
                    black_box(result)
                });
            });
            group.bench_function("autograd_embedding", |b| {
                let weights = w.clone().require_grad();
                let op = || {
                    let gradients = weights.embedding(vocabulary.clone()).sum().backward();
                    weights.grad(&gradients).unwrap()
                };
                finite(op());
                b.iter(|| {
                    let result = op();
                    device.sync().unwrap();
                    black_box(result)
                });
            });
        }
        group.finish();
    }
    assert_eq!(
        count, 36,
        "update the fixture generator when supported formats change"
    );
}

fn finite<const D: usize>(x: Tensor<D>) {
    assert!(
        x.to_data()
            .try_to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
}
