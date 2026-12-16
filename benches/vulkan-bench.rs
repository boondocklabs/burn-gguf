//! Synchronized SmolLM2 Vulkan throughput probe for llama.cpp comparisons.
use burn_gguf::{
    GgufLoader, LoadOptions, PackedWeight,
    burn::tensor::{Device, DeviceKind, Int, Tensor, TensorData},
    load_text_model,
    model::{decoder::DecoderModel, llama::Llama},
};
use cubecl::logging::{Execution, ExecutionKind, ExecutionObservation, ExecutionObserver};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::Instant,
};

#[derive(Default)]
struct Counter(Mutex<BTreeMap<&'static str, usize>>);
impl ExecutionObserver for Counter {
    fn observe(&self, execution: &Execution) {
        if let ExecutionKind::Kernel { name, .. } = execution.kind {
            *self.0.lock().unwrap().entry(name).or_default() += 1;
        }
    }
}

fn main() -> anyhow::Result<()> {
    let option = |name: &str, default| -> anyhow::Result<usize> {
        Ok(std::env::var(name)
            .ok()
            .map(|value| value.parse())
            .transpose()?
            .unwrap_or(default))
    };
    let prompt_len = option("VULKAN_BENCH_PROMPT", 32)?;
    let decode_len = option("VULKAN_BENCH_DECODE", 128)?;
    let rounds = option("VULKAN_BENCH_ROUNDS", 4)?;
    let context_len = option("VULKAN_BENCH_CONTEXT", prompt_len + decode_len)?;
    anyhow::ensure!(prompt_len > 0 && decode_len > 0 && rounds > 0);
    anyhow::ensure!(context_len >= prompt_len + decode_len);
    let path = std::env::args()
        .nth(1)
        .filter(|arg| arg != "--bench")
        .ok_or_else(|| anyhow::anyhow!("usage: vulkan-bench MODEL.gguf"))?;
    let loader = GgufLoader::open(&path)?;
    let runtime = burn_gguf::vulkan::VulkanRuntime::new(DeviceKind::DefaultDevice);
    let measured = bench(
        &loader,
        runtime.device(),
        prompt_len,
        decode_len,
        context_len,
        rounds,
    );
    let shutdown = runtime.finish();
    measured.and(shutdown)
}

fn bench(
    loader: &GgufLoader,
    device: &Device,
    prompt_len: usize,
    decode_len: usize,
    context_len: usize,
    rounds: usize,
) -> anyhow::Result<()> {
    let start = Instant::now();
    let model = load_text_model(loader, LoadOptions::default(), device)?;
    device.sync()?;
    println!("load_ms={:.3}", start.elapsed().as_secs_f64() * 1e3);

    let prompt = vec![17u32; prompt_len];
    for round in 0..rounds {
        let mut session = model.new_session(context_len);
        let start = Instant::now();
        let logits = session
            .prefill(&prompt)?
            .try_to_data()?
            .try_to_vec::<f32>()?;
        anyhow::ensure!(logits.iter().all(|x| x.is_finite()), "nonfinite prefill");
        let prefill_ms = start.elapsed().as_secs_f64() * 1e3;
        if round + 1 == rounds
            && let Some(path) = std::env::var_os("VULKAN_BENCH_PREFILL_LOGITS")
        {
            std::fs::write(path, serde_json::to_vec(&logits)?)?;
        }
        let mut decode_ms = Vec::with_capacity(decode_len);
        for step in 0..decode_len {
            let start = Instant::now();
            let logits = session.decode(17)?;
            anyhow::ensure!(logits.iter().all(|x| x.is_finite()), "nonfinite decode");
            decode_ms.push(start.elapsed().as_secs_f64() * 1e3);
            if round + 1 == rounds
                && step + 1 == decode_len
                && let Some(path) = std::env::var_os("VULKAN_BENCH_LOGITS")
            {
                std::fs::write(path, serde_json::to_vec(&logits)?)?;
            }
        }
        let sum: f64 = decode_ms.iter().sum();
        decode_ms.sort_by(f64::total_cmp);
        println!(
            "round={round} pp{prompt_len}_ms={prefill_ms:.3} tg{decode_len}_ms={sum:.3} tg_tok_s={:.1} tg_median_ms={:.3}",
            decode_len as f64 * 1e3 / sum,
            decode_ms[decode_len / 2]
        );
    }
    if std::env::var_os("VULKAN_BENCH_SKIP_MICRO").is_none() {
        for name in ["blk.0.attn_q.weight", "token_embd.weight"] {
            let info = loader.tensor_info(name)?;
            let cols = info.shape[0] as usize;
            let weight = loader.tensor_gpu(name, device)?;
            for batch in [1, 32] {
                let input = Tensor::<2>::from_data(
                    TensorData::new(vec![0.125f32; batch * cols], [batch, cols]),
                    device,
                );
                let mut times = Vec::new();
                for iter in 0..21 {
                    let start = Instant::now();
                    let output = weight
                        .matmul(input.clone(), 0)
                        .try_to_data()?
                        .try_to_vec::<f32>()?;
                    anyhow::ensure!(output.iter().all(|x| x.is_finite()), "nonfinite {name}");
                    if iter > 0 {
                        times.push(start.elapsed().as_secs_f64() * 1e3);
                    }
                }
                times.sort_by(f64::total_cmp);
                println!("kernel={name} batch={batch} median_ms={:.4}", times[10]);
            }
        }
    }
    if std::env::var_os("VULKAN_BENCH_FUSED_MICRO").is_some() {
        let q = loader.tensor_gpu("blk.0.attn_q.weight", device)?;
        let k = loader.tensor_gpu("blk.0.attn_k.weight", device)?;
        let v = loader.tensor_gpu("blk.0.attn_v.weight", device)?;
        let input = Tensor::<2>::from_data(
            TensorData::new(vec![0.125f32; q.shape()[2]], [1, q.shape()[2]]),
            device,
        );
        let mut times = Vec::new();
        for iter in 0..11 {
            let start = Instant::now();
            let (out_q, out_k, out_v) = PackedWeight::q8_three(input.clone(), &q, &k, &v);
            for output in [out_q, out_k, out_v] {
                let values = output.try_to_data()?.try_to_vec::<f32>()?;
                anyhow::ensure!(values.iter().all(|x| x.is_finite()));
            }
            if iter > 0 {
                times.push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        times.sort_by(f64::total_cmp);
        println!("kernel=fused_qkv batch=1 median_ms={:.4}", times[5]);

        let gate = loader.tensor_gpu("blk.0.ffn_gate.weight", device)?;
        let up = loader.tensor_gpu("blk.0.ffn_up.weight", device)?;
        let mut times = Vec::new();
        for iter in 0..11 {
            let start = Instant::now();
            let output = PackedWeight::q8_swiglu(input.clone(), &gate, &up)
                .try_to_data()?
                .try_to_vec::<f32>()?;
            anyhow::ensure!(output.iter().all(|x| x.is_finite()));
            if iter > 0 {
                times.push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        times.sort_by(f64::total_cmp);
        println!("kernel=fused_swiglu batch=1 median_ms={:.4}", times[5]);
    }
    if std::env::var_os("VULKAN_BENCH_TRACE").is_some() {
        let typed = Llama::load_decoder(loader, LoadOptions::default(), device)?;
        let mut cache = typed.new_cache();
        let prefill = typed.append(
            Tensor::<2, Int>::from_data(TensorData::new(vec![17i32; 32], [1, 32]), device),
            &mut cache,
        )?;
        let _ = prefill.try_to_data()?.try_to_vec::<f32>()?;
        for _ in 0..3 {
            let _ = typed
                .append(Tensor::<2, Int>::from_data([[17]], device), &mut cache)?
                .try_to_data()?
                .try_to_vec::<f32>()?;
        }
        let counter = Arc::new(Counter::default());
        let guard = ExecutionObservation::new(counter.clone());
        let start = Instant::now();
        let result = typed.append(Tensor::<2, Int>::from_data([[17]], device), &mut cache)?;
        let issue_ms = start.elapsed().as_secs_f64() * 1e3;
        let sync = Instant::now();
        device.sync()?;
        let sync_ms = sync.elapsed().as_secs_f64() * 1e3;
        let read = Instant::now();
        let _ = result.try_to_data()?.try_to_vec::<f32>()?;
        let read_ms = read.elapsed().as_secs_f64() * 1e3;
        drop(guard);
        let counts = counter.0.lock().unwrap();
        println!(
            "trace issue_ms={issue_ms:.3} sync_ms={sync_ms:.3} read_ms={read_ms:.3} launches={}",
            counts.values().sum::<usize>()
        );
        for (name, count) in counts.iter() {
            println!("trace_kernel count={count} name={name}");
        }
    }
    Ok(())
}
