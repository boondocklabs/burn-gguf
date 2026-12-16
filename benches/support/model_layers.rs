//! Checkpoint-free dense layer components with the same shapes at each quant.
use super::{finish_upload, packed::payload};
use burn_gguf::{
    PackedWeight,
    burn::{
        module::Param,
        nn::RmsNorm,
        tensor::{Device, Shape, Tensor, TensorData, activation},
    },
};
use criterion::{Criterion, Throughput};
use gguf_rs::GGMLType;
use std::hint::black_box;

struct Workload {
    group: &'static str,
    hidden: usize,
    intermediate: usize,
    kv: usize,
    tokens: &'static [usize],
}

const SMALL: Workload = Workload {
    group: "gpu/model_layers",
    hidden: 512,
    intermediate: 1536,
    kv: 128,
    tokens: &[1, 32],
};

const LARGE: Workload = Workload {
    group: "gpu/model_layers_large",
    hidden: 2048,
    intermediate: 5632,
    kv: 512,
    tokens: &[1, 32, 128],
};

fn weight(format: u32, rows: usize, cols: usize, device: &Device) -> PackedWeight {
    let kind = GGMLType::try_from(format).unwrap();
    let (block, bytes) = kind.block_layout().unwrap();
    assert_eq!(rows * cols % block, 0);
    let raw = payload(format, rows * cols / block, bytes);
    PackedWeight::from_gguf(&raw, Shape::new([rows, cols]), format, device).unwrap()
}

fn input(tokens: usize, hidden: usize, device: &Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(
            (0..tokens * hidden)
                .map(|i| ((i * 13 + i / hidden * 37) % 107) as f32 / 67. - 0.8)
                .collect::<Vec<_>>(),
            [tokens, hidden],
        ),
        device,
    )
}

pub(super) fn bench(c: &mut Criterion, device: &Device) {
    match std::env::var("BURN_GGUF_BENCH_LAYER_SHAPE").as_deref() {
        Ok("small") => bench_workload(c, device, &SMALL),
        Ok("large") => bench_workload(c, device, &LARGE),
        Ok("all") | Err(_) => {
            bench_workload(c, device, &SMALL);
            bench_workload(c, device, &LARGE);
        }
        Ok(other) => panic!("invalid BURN_GGUF_BENCH_LAYER_SHAPE={other:?}; use small|large|all"),
    }
}

fn bench_workload(c: &mut Criterion, device: &Device, workload: &Workload) {
    let q8_activations = std::env::var("BURN_GGUF_BENCH_Q4K_Q8_ACTIVATIONS").as_deref() == Ok("1");
    // These cover common dense-model weights. Keep every shape identical
    // between formats so the quant comparison is directly interpretable.
    for (label, format) in [
        ("f16", 1),
        ("q4_0", 2),
        ("q8_0", 8),
        ("q4_k", 12),
        ("q5_k", 13),
        ("q6_k", 14),
        ("iq4_xs", 23),
    ] {
        if q8_activations && format != GGMLType::Q4_K as u32 {
            continue;
        }
        let hidden = workload.hidden;
        let packed =
            |rows, cols| weight(format, rows, cols, device).with_q8_activations(q8_activations);
        let q = packed(hidden, hidden);
        let k = packed(workload.kv, hidden);
        let v = packed(workload.kv, hidden);
        let output = packed(hidden, hidden);
        let gate = packed(workload.intermediate, hidden);
        let up = packed(workload.intermediate, hidden);
        let down = packed(hidden, workload.intermediate);
        let norm = RmsNorm {
            gamma: Param::from_tensor(Tensor::<1>::ones([hidden], device)),
            epsilon: 1e-6,
        };
        finish_upload(device);
        let mut group = c.benchmark_group(format!("{}/{label}", workload.group));
        for &tokens in workload.tokens {
            let x = input(tokens, hidden, device);
            let attention_projections = || {
                let n = norm.forward(x.clone());
                let query = q.matmul(n.clone(), 0);
                let key = k.matmul(n.clone(), 0);
                let value = v.matmul(n, 0);
                let projected = output.matmul(query, 0);
                (projected, key, value)
            };
            let ffn = || {
                let n = norm.forward(x.clone());
                let gated = activation::silu(gate.matmul(n.clone(), 0)) * up.matmul(n, 0);
                x.clone() + down.matmul(gated, 0)
            };
            group.throughput(Throughput::Elements(tokens as u64));
            group.bench_function(format!("attention_projections/{tokens}"), |b| {
                let warm = attention_projections();
                device.sync().unwrap();
                black_box(warm);
                b.iter(|| {
                    let result = attention_projections();
                    device.sync().unwrap();
                    black_box(result)
                });
            });
            group.bench_function(format!("ffn/{tokens}"), |b| {
                let warm = ffn();
                device.sync().unwrap();
                black_box(warm);
                b.iter(|| {
                    let result = ffn();
                    device.sync().unwrap();
                    black_box(result)
                });
            });
        }
        group.finish();
    }
}
