//! Checkpoint-free workloads for the custom attention and recurrence dispatches.
use burn_gguf::{
    burn::tensor::{Device, FloatDType, Int, IntDType, Tensor, TensorData},
    model::kernel_bench as op,
};
use criterion::{BenchmarkGroup, Criterion, measurement::WallTime};
use std::hint::black_box;

fn values<const D: usize>(shape: [usize; D], d: &Device, seed: usize) -> Tensor<D> {
    let data = (0..shape.iter().product::<usize>())
        .map(|i| (((i * 13 + i / 101 + seed * 31) % 101) as f32 - 50.) / 71.)
        .collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(data, shape), d)
}

fn timed<R>(
    g: &mut BenchmarkGroup<'_, WallTime>,
    d: &Device,
    name: impl AsRef<str>,
    f: impl Fn() -> R,
) {
    g.bench_function(name.as_ref(), |b| {
        let warm = f();
        d.sync().unwrap();
        drop(warm);
        b.iter(|| {
            let result = f();
            d.sync().unwrap();
            black_box(result)
        });
    });
}

pub(super) fn bench(c: &mut Criterion, d: &Device, cuda: bool) {
    if cuda {
        cuda_attention(c, d);
        recurrence(c, d);
    } else {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let mut g = c.benchmark_group("gpu/model_kernels/metal_attention");
            let (kv, groups, dim) = (4, 4, 128);
            let q = values([1, kv, groups, 1, dim], d, 1);
            for keys in [64, 128, 512, 2048] {
                let k = values([1, kv, keys, dim], d, 2).cast(FloatDType::F16);
                let v = values([1, kv, keys, dim], d, 3).cast(FloatDType::F16);
                timed(&mut g, d, format!("decode/{keys}"), || {
                    op::decode_attention(q.clone(), k.clone(), v.clone(), keys)
                });
            }
            g.finish();
        }
    }
}

fn cuda_attention(c: &mut Criterion, d: &Device) {
    let (heads, kv, dim, capacity) = (16, 4, 128, 1024);
    let mut g = c.benchmark_group("gpu/model_kernels/cuda_attention");
    let pos = Tensor::<1, Int>::from_data([511i32], d).cast(IntDType::I32);
    let token = Tensor::<2, Int>::from_data([[99i32]], d).cast(IntDType::I32);
    let q1 = values([1, 1, heads * dim], d, 1);
    let q32 = values([1, 32, heads * dim], d, 2);
    let cache_k = values([1, kv, capacity, dim], d, 3);
    let cache_v = values([1, kv, capacity, dim], d, 4);
    let k = values([1, 1, kv * dim], d, 5);
    let v = values([1, 1, kv * dim], d, 6);
    let probabilities = values([32, 128], d, 7);
    timed(&mut g, d, "router_topk", || {
        op::topk(probabilities.clone(), 8)
    });
    timed(&mut g, d, "rope", || {
        op::rope(q32.clone(), heads, dim, 480, 10000.)
    });
    timed(&mut g, d, "graph_rope", || {
        op::graph_rope(q1.clone(), pos.clone(), heads, dim, 10000.)
    });
    timed(&mut g, d, "refresh_inputs", || {
        op::refresh_inputs(token.clone(), pos.clone(), 99, 511)
    });
    for dtype in [FloatDType::F32, FloatDType::F16] {
        let ck = cache_k.clone().cast(dtype);
        let cv = cache_v.clone().cast(dtype);
        let tag = if dtype == FloatDType::F16 {
            "f16_kv"
        } else {
            "f32_kv"
        };
        for keys in [128, 512] {
            timed(&mut g, d, format!("decode/{tag}/{keys}"), || {
                op::attention(
                    q1.clone(),
                    ck.clone(),
                    cv.clone(),
                    heads,
                    kv,
                    dim,
                    511,
                    512 - keys,
                    0,
                    keys,
                )
            });
        }
        timed(&mut g, d, format!("prefill/{tag}"), || {
            op::attention_batched(
                q32.clone(),
                ck.clone(),
                cv.clone(),
                heads,
                kv,
                dim,
                480,
                0,
                0,
                512,
            )
        });
        timed(&mut g, d, format!("graph_decode/{tag}"), || {
            op::graph_attention(
                q1.clone(),
                ck.clone(),
                cv.clone(),
                pos.clone(),
                heads,
                kv,
                dim,
                512,
                0,
            )
        });
        timed(&mut g, d, format!("cache_resize/{tag}"), || {
            op::cache_resize(ck.clone(), cv.clone(), capacity * 2, 512)
        });
        timed(&mut g, d, format!("cache_write_cow/{tag}"), || {
            op::cache_write(k.clone(), v.clone(), ck.clone(), cv.clone(), 511, 10000.)
        });
        // Graph writes alias their own stable buffers. Allocate separate
        // backing storage so this case does not mutate another case's inputs.
        let gk = values([1, kv, capacity, dim], d, 8).cast(dtype);
        let gv = values([1, kv, capacity, dim], d, 9).cast(dtype);
        timed(&mut g, d, format!("graph_cache_write/{tag}"), || {
            op::graph_cache_write(
                k.clone(),
                v.clone(),
                gk.clone(),
                gv.clone(),
                pos.clone(),
                10000.,
            )
        });
    }
    g.finish();
}

fn recurrence(c: &mut Criterion, d: &Device) {
    let mut g = c.benchmark_group("gpu/model_kernels/cuda_recurrence");
    let (kh, vh, dim, width) = (4, 8, 64, 4);
    let channels = (2 * kh + vh) * dim;
    let weights = values([channels, width], d, 2);
    let history = values([channels, width - 1], d, 3);
    let state = values([vh, dim, dim], d, 4);
    let a = values([vh], d, 5) - 3.;
    let bias = values([vh], d, 6);
    for n in [1, 32] {
        let input = values([1, n, channels], d, 1);
        let alpha = values([1, n, vh], d, 7);
        let beta = values([1, n, vh], d, 8);
        let q = values([1, n, vh * dim], d, 9);
        timed(&mut g, d, format!("conv/{n}"), || {
            op::conv(input.clone(), weights.clone(), history.clone())
        });
        timed(&mut g, d, format!("delta/{n}"), || {
            op::delta(
                input.clone(),
                alpha.clone(),
                beta.clone(),
                a.clone(),
                bias.clone(),
                state.clone(),
                kh,
                1e-6,
            )
        });
        timed(&mut g, d, format!("rope/{n}"), || {
            op::qwen_rope(q.clone(), vh, dim, dim / 2, 480, 10000.)
        });
    }
    g.finish();
}
