//! Single-sequence Qwen4 throughput at nested prompt lengths on CUDA.
//! Run with the model, tokenizer.json, and a plain text fixture as arguments.
use anyhow::{Result, ensure};
use burn_gguf::{
    DecoderModel, GgufLoader, LoadOptions,
    burn::tensor::{Device, Int, Tensor, TensorData},
    model::qwen::qwen4::Qwen4,
};
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;

fn ids(tokens: &[i32], device: &Device) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [1, tokens.len()]), device)
}

fn main() -> Result<()> {
    let [gguf, tokenizer, fixture]: [String; 3] = std::env::args()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow::anyhow!("usage: qwen4_bench MODEL.gguf tokenizer.json fixture.txt"))?;
    let max_prompt =
        std::env::var("QWEN4_BENCH_MAX_PROMPT").map_or(Ok(16384), |s| s.parse::<usize>())?;
    ensure!(
        [1024, 4096, 8192, 16384].contains(&max_prompt),
        "invalid maximum prompt length"
    );
    let trials = std::env::var("QWEN4_BENCH_TRIALS").map_or(Ok(1), |s| s.parse::<usize>())?;
    ensure!(trials > 0, "expected a positive number of trials");
    let tok = Tokenizer::from_file(tokenizer).map_err(anyhow::Error::msg)?;
    let encoded = tok
        .encode(std::fs::read_to_string(fixture)?, false)
        .map_err(anyhow::Error::msg)?;
    ensure!(encoded.len() >= 104, "fixture too short");
    let tokens: Vec<i32> = encoded
        .get_ids()
        .iter()
        .cycle()
        .take(16384 + 104)
        .map(|&t| t as i32)
        .collect();
    let device = Device::cuda(0);
    let model = Qwen4::load_decoder(
        &GgufLoader::open(&gguf)?,
        LoadOptions {
            q8_activations: false,
            kv_f16: false,
        },
        &device,
    )?;
    let chunk = model.prefill_chunk_size(max_prompt);
    eprintln!("loaded, chunk={chunk}, fixture tokens={}", encoded.len());
    {
        let mut cold = model.new_cache();
        for part in tokens[..128].chunks(chunk) {
            model.append_without_logits(ids(part, &device), &mut cold)?;
        }
        for token in &tokens[128..136] {
            let _ = model
                .append(ids(&[*token], &device), &mut cold)?
                .try_into_data()?;
        }
    }
    device.sync()?;
    println!("context,prefill_seconds,prefill_tps,decode_seconds,decode_tps");
    for trial in 1..=trials {
        eprintln!("trial {trial}/{trials}");
        let mut cache = model.new_cache();
        let mut elapsed = Duration::ZERO;
        for end in [1024, 4096, 8192, 16384] {
            if end > max_prompt {
                break;
            }
            let start = Qwen4::cache_position(&cache);
            for block in tokens[start..end].chunks(512) {
                let now = Instant::now();
                for part in block.chunks(chunk) {
                    model.append_without_logits(ids(part, &device), &mut cache)?;
                }
                device.sync()?;
                elapsed += now.elapsed();
                eprintln!(
                    "prefill {} {:.3}s",
                    Qwen4::cache_position(&cache),
                    elapsed.as_secs_f64()
                );
            }
            ensure!(Qwen4::cache_position(&cache) == end);
            // Fork the state so no decode tokens enter the next prompt.
            let mut branch = cache.clone();
            let mut timer = Instant::now();
            let mut last = Vec::new();
            for (i, &token) in tokens[16384..].iter().enumerate() {
                if i == 8 {
                    timer = Instant::now();
                }
                last = model
                    .append(ids(&[token], &device), &mut branch)?
                    .try_into_data()?
                    .try_to_vec::<f32>()?;
                std::hint::black_box(&last);
            }
            let decode = timer.elapsed().as_secs_f64();
            ensure!(
                last.len() == 248320 && last.iter().all(|x| x.is_finite()),
                "invalid logits"
            );
            ensure!(Qwen4::cache_position(&branch) == end + 104);
            let prefill = elapsed.as_secs_f64();
            println!(
                "{end},{prefill:.6},{:.3},{decode:.6},{:.3}",
                end as f64 / prefill,
                96. / decode
            );
            device.sync()?;
        }
    }
    Ok(())
}
