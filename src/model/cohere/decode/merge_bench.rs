//! Run ignored sweeps separately with --test-threads=1 --nocapture.
//! MERGE_MODES defaults to 0,1,2,3. Bit 0 selects aligned scratch, bit 1
//! selects parallel loads (striped on M1 Max, one cube per head for long
//! lists elsewhere). Mode 4 uses production dispatch. For K loads start
//! with 5 (FP16x4) and compare 6 (FP16x8) with production merge settings.
//! MERGE_CONTEXTS accepts a comma-separated list of prompt lengths.
use super::*;
use burn::tensor::{FloatDType, TensorData};
use std::time::Instant;

fn device() -> Device {
    #[cfg(feature = "cuda")]
    return Device::cuda(0);
    #[cfg(not(feature = "cuda"))]
    Device::metal()
}
fn select(mode: usize) {
    assert!(mode <= 6);
    attention::MERGE_MODE.store(mode, std::sync::atomic::Ordering::Relaxed);
}
static SWEEP: std::sync::Mutex<()> = std::sync::Mutex::new(());
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        select(4);
    }
}

fn list(name: &str, default: &str) -> Vec<usize> {
    std::env::var(name)
        .unwrap_or_else(|_| default.into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect()
}
fn order(trial: usize) -> Vec<usize> {
    let mut modes = list("MERGE_MODES", "0,1,2,3");
    assert!(matches!(modes[0], 0 | 5));
    let n = modes.len();
    modes.rotate_left(trial % n);
    if n > 2 && trial % 2 == 1 {
        modes.reverse();
    }
    modes
}

#[test]
#[ignore = "requires native GPU graph replay"]
fn isolated_merge_sweep() {
    let _lock = SWEEP.lock().unwrap();
    let _reset = Reset;
    let device = device();
    let data = |n: usize, s: usize| {
        (0..n)
            .map(|i| ((i * s % 127) as f32 - 63.) / 64.)
            .collect::<Vec<_>>()
    };
    let q = Tensor::<3>::from_data(TensorData::new(data(4096, 29), [1, 1, 4096]), &device);
    for n in list("MERGE_CONTEXTS", "128,1024,4096,8192,16384,32768,65536") {
        for window in [0, 4096] {
            let bound = graph_bound(n, n + 104).min(if window == 0 { usize::MAX } else { window });
            let cap = bound.next_power_of_two();
            let cache = |s| {
                Tensor::<4>::from_data(
                    TensorData::new(data(4 * cap * 128, s), [1, 4, cap, 128]),
                    &device,
                )
                .cast(FloatDType::F16)
            };
            let (k, v) = (cache(7), cache(17));
            let pos = Tensor::<1, Int>::from_data([(n + 55) as i32], &device).cast(IntDType::I32);
            let run = || {
                attention::graph_attention(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    pos.clone(),
                    32,
                    4,
                    128,
                    bound,
                    window,
                )
            };
            select(0);
            let expected = run().to_data().try_to_vec::<f32>().unwrap();
            for trial in 0..5 {
                for mode in order(trial) {
                    select(mode);
                    let (graph, out) = crate::model::decoder::capture_step(&device, || {
                        (0..8).map(|_| run()).collect::<Vec<_>>()
                    })
                    .unwrap();
                    // Bindings stay alive through the final sync. Replays serialize writes.
                    let replay =
                        || unsafe { Dispatch::graph_replay(device.as_dispatch(), &graph).unwrap() };
                    replay();
                    let actual = out[7].to_data().try_to_vec::<f32>().unwrap();
                    let err = actual
                        .iter()
                        .zip(&expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    assert!(
                        actual.iter().all(|a| a.is_finite()) && err == 0.0,
                        "{mode} {n} {window} {err}"
                    );
                    for _ in 0..2 {
                        replay();
                    }
                    device.sync().unwrap();
                    let start = Instant::now();
                    for _ in 0..12 {
                        replay();
                    }
                    device.sync().unwrap();
                    println!(
                        "attention,{mode},{n},{window},{trial},{:.4},{err}",
                        start.elapsed().as_secs_f64() * 1e6 / 96.
                    );
                }
            }
        }
    }
}
fn ids(file: &str) -> Vec<u32> {
    let root = std::path::PathBuf::from(
        std::env::var_os("BURN_GGUF_BENCH_NORTH_IDS").unwrap_or_else(|| ".".into()),
    );
    let bytes = std::fs::read(root.join(file)).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn greedy(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v >= x[best] {
            best = i;
        }
    }
    assert!(x[best].is_finite());
    best
}
#[test]
#[ignore = "requires North Q4_K_M, prompt-N.bin and decode-inputs.bin"]
fn model_merge_sweep() {
    use crate::{GgufLoader, LoadOptions, model::cohere::NorthTensorCores};
    let _lock = SWEEP.lock().unwrap();
    let _reset = Reset;
    let device = device();
    let loader = GgufLoader::open(&std::env::var("NORTH_GGUF").unwrap()).unwrap();
    let precision = if cfg!(feature = "cuda") {
        NorthTensorCores::Fp8Prefill
    } else {
        NorthTensorCores::QuantizedPrefill
    };
    let model =
        NorthMiniCode::load_with_tensor_cores(&loader, LoadOptions::default(), &device, precision)
            .unwrap();
    drop(loader);
    let decode = ids("decode-inputs.bin");
    assert_eq!(decode.len(), 104);
    let reuse = std::env::var_os("MERGE_PREFILL_SNAPSHOT").is_some();
    let mut snapshot = model.new_cache();
    let mut previous = Vec::new();
    for n in list("MERGE_CONTEXTS", "128,1024,4096,8192,16384") {
        let prompt = ids(&format!("prompt-{n}.bin"));
        assert_eq!(prompt.len(), n);
        let mut expected = Vec::<Vec<f32>>::new();
        for trial in 0..5 {
            let mut modes = order(trial);
            let control = modes[0];
            if trial == 0 && !reuse {
                modes.insert(1, control);
            }
            for mode in modes {
                select(mode);
                let mut cache = if reuse
                    && prompt.starts_with(&previous)
                    && (snapshot.position == n || snapshot.position.is_multiple_of(1024))
                {
                    snapshot.clone()
                } else {
                    model.new_cache()
                };
                let mut chunks = prompt[cache.position..].chunks(1024).peekable();
                while let Some(chunk) = chunks.next() {
                    let input = tokens(chunk, &device).unwrap();
                    if reuse {
                        println!("prefill,{n},{}", cache.position);
                    }
                    if chunks.peek().is_some() {
                        model.append_without_logits(input, &mut cache).unwrap();
                    } else {
                        let logits = model
                            .append(input, &mut cache)
                            .unwrap()
                            .into_data()
                            .try_to_vec::<f32>()
                            .unwrap();
                        std::hint::black_box(greedy(&logits));
                    }
                }
                if reuse && trial == 0 && mode == control {
                    snapshot = cache.clone();
                    previous = prompt.clone();
                }
                let mut session =
                    NorthDecodeSession::new(&model, cache, &device).with_context_hint(n + 104);
                let mut predictions = Vec::new();
                let mut replay = Vec::new();
                let mut start = Instant::now();
                let mut err = 0f32;
                let mut changed = 0;
                for (step, &id) in decode.iter().enumerate() {
                    if step == 8 {
                        start = Instant::now();
                    }
                    replay.push(id);
                    let logits = session.step(id).unwrap();
                    predictions.push(greedy(&logits));
                    if trial == 0 {
                        assert_eq!(logits.len(), model.model_info().vocab);
                        assert!(logits.iter().all(|x| x.is_finite()));
                        if expected.len() == step {
                            expected.push(logits);
                        } else {
                            let r = &expected[step];
                            changed += usize::from(greedy(r) != greedy(&logits));
                            for (a, b) in logits.iter().zip(r) {
                                err = err.max((a - b).abs());
                            }
                            // Compare candidates to the second, warmed independent control.
                            if mode == control {
                                expected[step] = logits;
                            }
                        }
                    } else {
                        std::hint::black_box(logits);
                    }
                }
                let rate = 96. / start.elapsed().as_secs_f64();
                std::hint::black_box((predictions, replay));
                assert_eq!((session.captures, session.replays), (1, 102));
                if trial == 0 {
                    println!("logits,{mode},{n},{err},{changed}");
                    if mode != control {
                        assert_eq!((err, changed), (0.0, 0), "mode {mode}, prompt {n}");
                    }
                } else {
                    println!("decode,{mode},{n},{trial},{rate:.5}");
                }
            }
        }
    }
}

/// Exact binary fractions make the host inputs identical to the FP16 cache.
/// Compare every coordinate to a stable FP64 softmax, including empty future
/// partitions, partial eight-part groups and non-power-of-two ring wrap.
#[test]
#[ignore = "requires native GPU"]
fn merge_matches_host_attention() {
    let _lock = SWEEP.lock().unwrap();
    let _reset = Reset;
    let device = device();
    let data = |len: usize, s: usize| {
        (0..len)
            .map(|i| ((i * s % 251) as f32 - 125.) / 128.)
            .collect::<Vec<_>>()
    };
    let query = data(4096, 13);
    let q = Tensor::<3>::from_data(TensorData::new(query.clone(), [1, 1, 4096]), &device);
    for (bound, window, capacity, positions) in [
        (4096usize, 4096usize, 4103usize, [127usize, 128, 4095, 8319]),
        (4225, 0, 8192, [0, 4095, 4096, 4224]),
        (8321, 0, 16384, [8191, 8192, 8319, 8320]),
    ] {
        let keys = data(capacity * 512, 29);
        let values = data(capacity * 512, 41);
        let upload = |x: Vec<f32>| {
            Tensor::<4>::from_data(TensorData::new(x, [1, 4, capacity, 128]), &device)
                .cast(FloatDType::F16)
        };
        let (k, v) = (upload(keys.clone()), upload(values.clone()));
        for pos in positions {
            let mut expected = vec![0f64; 4096];
            for head in 0..32 {
                let mut scores = Vec::new();
                let mut max = f64::NEG_INFINITY;
                for token in (pos + 1).saturating_sub(bound)..=pos {
                    let offset = (head / 8 * capacity + token % capacity) * 128;
                    let score = (0..128)
                        .map(|d| query[head * 128 + d] as f64 * keys[offset + d] as f64)
                        .sum::<f64>()
                        / 128f64.sqrt();
                    scores.push((offset, score));
                    max = max.max(score);
                }
                let mut mass = 0.0;
                let out = &mut expected[head * 128..(head + 1) * 128];
                for (offset, score) in scores {
                    let w = (score - max).exp();
                    mass += w;
                    for (dst, &x) in out.iter_mut().zip(&values[offset..offset + 128]) {
                        *dst += w * x as f64;
                    }
                }
                for y in out {
                    *y /= mass;
                }
            }
            let position = Tensor::<1, Int>::from_data([pos as i32], &device).cast(IntDType::I32);
            for mode in 0..=6 {
                select(mode);
                let actual = attention::graph_attention(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    position.clone(),
                    32,
                    4,
                    128,
                    bound,
                    window,
                )
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
                assert_eq!(actual.len(), expected.len());
                let mut max = 0f64;
                for (&a, &b) in actual.iter().zip(&expected) {
                    let err = (a as f64 - b).abs();
                    assert!(err < 2e-5, "{mode} {pos} {window} {a} vs {b}");
                    max = max.max(err);
                }
                println!("reference,{mode},{pos},{window},{max}");
            }
        }
    }
}
