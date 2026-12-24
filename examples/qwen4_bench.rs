//! Single-sequence Qwen4 throughput at nested prompt lengths on CUDA.
//! Run with the model, tokenizer.json, and a plain text fixture as arguments.
use anyhow::{Result, ensure};
use burn_gguf::{
    DecoderModel, GgufLoader, LoadOptions, TextSession,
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
    let verify = std::env::var_os("QWEN4_BENCH_VERIFY").is_some();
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
    let kv = std::env::var("QWEN4_BENCH_KV").unwrap_or_else(|_| "f16".into());
    ensure!(
        matches!(kv.as_str(), "f16" | "f32"),
        "expected f16 or f32 KV"
    );
    let model = Qwen4::load_decoder(
        &GgufLoader::open(&gguf)?,
        LoadOptions {
            q8_activations: false,
            kv_f16: kv == "f16",
        },
        &device,
    )?;
    let chunk = model.prefill_chunk_size(max_prompt);
    eprintln!(
        "loaded, kv={kv}, chunk={chunk}, fixture tokens={}",
        encoded.len()
    );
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
        // Verification also forks just before the graph-to-eager transition.
        let lengths: &[usize] = if verify {
            &[1024, 2041]
        } else {
            &[1024, 4096, 8192, 16384]
        };
        for &end in lengths {
            if !verify && end > max_prompt {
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
            let mut branch = model.session(cache.clone());
            let mut reference = verify.then(|| cache.clone());
            let mut max_abs = 0f32;
            let mut min_cos = 1f64;
            let mut matches = 0;
            let count = if end == 2041 { 16 } else { 104 };
            let mut timer = Instant::now();
            let mut last = Vec::new();
            for (i, &token) in tokens[16384..16384 + count].iter().enumerate() {
                if !verify && i == 8 {
                    eprintln!(
                        "first 8 decode steps including setup {:.4}s",
                        timer.elapsed().as_secs_f64()
                    );
                    timer = Instant::now();
                }
                last = branch.decode(token as u32)?;
                if let Some(r) = &mut reference {
                    let expected = model
                        .append(ids(&[token], &device), r)?
                        .try_into_data()?
                        .try_to_vec::<f32>()?;
                    let diff = expected
                        .iter()
                        .zip(&last)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    ensure!(last.len() == expected.len() && last.iter().all(|x| x.is_finite()));
                    max_abs = max_abs.max(diff);
                    let argmax = |x: &[f32]| {
                        x.iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .unwrap()
                            .0
                    };
                    matches += usize::from(argmax(&last) == argmax(&expected));
                    let dot = |a: &[f32], b: &[f32]| {
                        a.iter()
                            .zip(b)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum::<f64>()
                    };
                    let cos = dot(&last, &expected)
                        / (dot(&last, &last) * dot(&expected, &expected)).sqrt();
                    ensure!(cos.is_finite(), "invalid cosine at step {i}");
                    min_cos = min_cos.min(cos);
                }
                std::hint::black_box(&last);
            }
            let decode = timer.elapsed().as_secs_f64();
            ensure!(
                last.len() == 248320 && last.iter().all(|x| x.is_finite()),
                "invalid logits"
            );
            ensure!(branch.position() == end + count);
            eprintln!("graph replays {}", branch.replays());
            if end == 1024 {
                ensure!(branch.replays() == 102);
            }
            if verify {
                if end == 2041 {
                    ensure!(branch.replays() == 5);
                }
                eprintln!(
                    "prompt {end}, top1 {matches}/{count}, min cosine {min_cos:.10}, max absolute difference {max_abs}"
                );
                ensure!(min_cos > 0.99, "decode diverged from eager");
                continue;
            }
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
