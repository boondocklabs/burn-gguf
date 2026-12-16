use super::{finish_upload, kernels::gpu_case};
use burn_gguf::{GgufLoader, LoadOptions, burn::tensor::Device, load_text_model};
use criterion::{BatchSize, Criterion, Throughput};
use std::{
    env,
    hint::black_box,
    path::Path,
    time::{Duration, Instant},
};

fn ids(path: &Path) -> Vec<u32> {
    let bytes = std::fs::read(path).unwrap();
    assert!(bytes.len() % 4 == 0, "expected little-endian u32 token IDs");
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn inference(
    c: &mut Criterion,
    device: &Device,
    path: &str,
    label: &str,
    prompt: &[u32],
    decode: &[u32],
) {
    assert!(!prompt.is_empty() && !decode.is_empty());
    let loader = GgufLoader::open(path).unwrap();
    let model = load_text_model(&loader, LoadOptions::default(), device).unwrap();
    drop(loader);
    finish_upload(device);
    let chunk = env::var("BURN_GGUF_BENCH_PREFILL_CHUNK")
        .map_or(32, |n| n.parse::<usize>().expect("valid prefill chunk"));
    assert!(chunk > 0);
    let make_session = || model.new_session(prompt.len() + decode.len());
    let prefill = |session: &mut Box<dyn burn_gguf::TextSession + '_>| {
        let mut chunks = prompt.chunks(chunk).peekable();
        while let Some(chunk) = chunks.next() {
            if chunks.peek().is_some() {
                session.prefill_without_logits(chunk).unwrap();
            } else {
                return session.prefill(chunk).unwrap().try_to_data().unwrap();
            }
        }
        unreachable!("nonempty prompt");
    };
    // Compile/JIT on an untimed request. Criterion's --quick mode cannot be
    // relied on to amortize first-use pipeline compilation on large models.
    {
        let mut session = make_session();
        let prefill = prefill(&mut session);
        let save = env::var_os("BURN_GGUF_BENCH_LOGITS_DIR").map(std::path::PathBuf::from);
        let dump = |index, data: Vec<f32>| {
            assert!(data.iter().all(|v| v.is_finite()), "nonfinite logits");
            if let Some(dir) = &save {
                std::fs::create_dir_all(dir).unwrap();
                std::fs::write(
                    dir.join(format!("{label}-{index}.f32")),
                    data.into_iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            }
        };
        dump(0, prefill.try_to_vec::<f32>().unwrap());
        for (i, &id) in decode.iter().enumerate() {
            let data = session.decode(id).unwrap();
            if i < 4 {
                dump(i + 1, data);
            } else {
                assert!(data.iter().all(|v| v.is_finite()), "nonfinite logits");
            }
        }
    }
    let mut group = c.benchmark_group(format!("gpu/{label}/inference"));
    group
        .sample_size(10)
        .sampling_mode(criterion::SamplingMode::Flat);
    group.throughput(Throughput::Elements(prompt.len() as u64));
    group.bench_function("prefill", |b| {
        b.iter_batched_ref(make_session, prefill, BatchSize::PerIteration)
    });
    group.throughput(Throughput::Elements(decode.len() as u64));
    group.bench_function("decode_window", |b| {
        b.iter_batched_ref(
            || {
                let mut session = make_session();
                prefill(&mut session);
                session
            },
            |session| {
                for &id in decode {
                    black_box(session.decode(id).unwrap());
                }
            },
            BatchSize::PerIteration,
        )
    });
    group.finish();
}

pub(super) fn north(c: &mut Criterion, device: &Device, path: &str, kernels: bool) {
    if kernels {
        let loader = GgufLoader::open(path).unwrap();
        let mut group = c.benchmark_group("gpu/north/projections_readback");
        for (name, n) in [
            ("blk.0.attn_v.weight", 1),
            ("blk.0.attn_v.weight", 32),
            ("token_embd.weight", 1),
            ("blk.2.ffn_gate_exps.weight", 1),
            ("blk.2.ffn_gate_exps.weight", 32),
        ] {
            gpu_case(&mut group, &loader, device, name, n);
        }
        group.finish();
    }
    if let Ok(dir) = env::var("BURN_GGUF_BENCH_NORTH_IDS") {
        let p = Path::new(&dir);
        let decode = ids(&p.join("generated.bin"));
        assert!(decode.len() >= 16, "need at least 16 decode tokens");
        inference(
            c,
            device,
            path,
            "north",
            &ids(&p.join("prompt.bin")),
            &decode[..16],
        );
    }
}

pub(super) fn qwen3(c: &mut Criterion, device: &Device, path: &str, kernels: bool) {
    if kernels {
        let loader = GgufLoader::open(path).unwrap();
        let mut group = c.benchmark_group("gpu/qwen3/projections_readback");
        let mut matched = false;
        for format in [12, 13, 14, 23] {
            if let Some(tensor) = loader
                .model()
                .tensors()
                .iter()
                .find(|t| t.kind == format && t.name.contains("ffn_") && t.shape.len() == 2)
            {
                matched = true;
                for n in [1, 32] {
                    gpu_case(&mut group, &loader, device, &tensor.name, n);
                }
            }
        }
        assert!(
            matched,
            "no Q4_K, Q5_K, Q6_K, or IQ4_XS FFN projections found; set BURN_GGUF_BENCH_SKIP_PROJECTIONS=1 for inference only"
        );
        group.finish();
    }
    if let Ok(dir) = env::var("BURN_GGUF_BENCH_QWEN3_IDS") {
        let p = Path::new(&dir);
        let decode = ids(&p.join("generated.bin"));
        assert!(decode.len() >= 16, "need at least 16 decode tokens");
        inference(
            c,
            device,
            path,
            "qwen3",
            &ids(&p.join("prompt.bin")),
            &decode[..16],
        );
    }
}

pub(super) fn startup(c: &mut Criterion, device: &Device, path: &str, tokenizer_path: &str) {
    let tokenizer = || tokenizers::Tokenizer::from_file(tokenizer_path).expect("parse tokenizer");
    let index = || GgufLoader::open(path).expect("index GGUF");
    let load_weights = |loader: &GgufLoader| {
        let model = load_text_model(loader, LoadOptions::default(), device).unwrap();
        finish_upload(device);
        model
    };
    let mut group = c.benchmark_group("gpu/startup_warm_cache");
    group
        .sample_size(10)
        .sampling_mode(criterion::SamplingMode::Flat);
    group.bench_function("index", |b| b.iter(|| black_box(index())));
    group.bench_function("tokenizer", |b| b.iter(|| black_box(tokenizer())));
    let loader = index();
    // Return from the measured interval before freeing resident allocations.
    // Limit the number of live models to one irrespective of sample size.
    group.bench_function("resident_weights", |b| {
        b.iter_custom(|iters| {
            (0..iters)
                .map(|_| {
                    let t = Instant::now();
                    let model = load_weights(&loader);
                    let elapsed = t.elapsed();
                    drop(black_box(model));
                    elapsed
                })
                .sum::<Duration>()
        })
    });
    for parallel in [false, true] {
        group.bench_function(
            if parallel {
                "total_parallel"
            } else {
                "total_serial"
            },
            |b| {
                b.iter_custom(|iters| {
                    (0..iters)
                        .map(|_| {
                            let t = Instant::now();
                            let (model, tok) = if parallel {
                                std::thread::scope(|scope| {
                                    let job = scope.spawn(tokenizer);
                                    let model = load_weights(&index());
                                    (model, job.join().unwrap())
                                })
                            } else {
                                let tok = tokenizer();
                                (load_weights(&index()), tok)
                            };
                            let elapsed = t.elapsed();
                            drop(black_box((model, tok)));
                            elapsed
                        })
                        .sum::<Duration>()
                })
            },
        );
    }
    group.finish();
}
