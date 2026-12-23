use super::*;
use crate::{
    ChatMessage, GenerationOptions, GgufLoader,
    model::{
        chat_template::ChatTemplate,
        cohere::{NorthConfig, NorthTensorCores},
    },
};
use std::time::Instant;

const TASK: &str = "Write a complete Rust 2024 command line tool wordlab in a single Rust code block. Use only std. Take two u32 operands (decimal, 0x hex, 0b binary, underscores allowed). Print a table of operation, decimal, hex and binary using a common print_row function and an array of (&str, u32) pairs. Include both inputs, AND, OR, XOR, NAND, NOR, XNOR, complements, rotate left and right, wrapping and saturating arithmetic, min, max, absolute difference, leading and trailing zeros, ones and reversed bits. Handle invalid arguments gracefully. Include a module with eight unit tests for the parser and operations. Aim for 130 clear lines of Rust.";

#[test]
#[ignore = "requires NORTH_GGUF, NORTH_TOKENIZER and CUDA"]
fn long_rust_program() -> Result<()> {
    let device = Device::cuda(0);
    let loader = GgufLoader::open(&std::env::var("NORTH_GGUF")?)?;
    let tokenizer =
        Tokenizer::from_file(std::env::var("NORTH_TOKENIZER")?).map_err(anyhow::Error::msg)?;
    let mut cfg = NorthConfig::from_gguf(&loader)?;
    cfg.execution.tensor_cores = NorthTensorCores::Fp8Prefill;
    let mut model = NorthMiniCode::new(cfg, &device);
    model.load_gguf(&loader, &device)?;
    let text = std::env::var("NORTH_RUST_PROMPT").unwrap_or_else(|_| TASK.into());
    let prompt = ChatTemplate::from_gguf(&loader)?.render(
        &[ChatMessage {
            assistant: false,
            reasoning: String::new(),
            text,
        }],
        "",
        GenerationOptions {
            thinking: Some(false),
            ..Default::default()
        },
    )?;
    let input = tokenizer
        .encode(format!("{prompt}```rust\n"), false)
        .map_err(anyhow::Error::msg)?;
    let prompt = input.get_ids();
    let limit = 4096;
    let grammar = RustGrammar::new(&tokenizer)?;
    let repetitions: usize = std::env::var("NORTH_RUNS")
        .unwrap_or_else(|_| "3".into())
        .parse()?;
    let mut session = NorthSchemaSession::for_rust(&model, &grammar, prompt.len() + limit)?;
    println!("prompt={} capacity={}", prompt.len(), prompt.len() + limit);
    let start = Instant::now();
    let first = session.generate_rust(prompt, limit)?;
    println!(
        "first={:?} generated={} bytes={} lines={} rejected={}",
        start.elapsed(),
        first.ids.len(),
        first.source.len(),
        first.source.lines().count(),
        first.rejected
    );
    if let Ok(path) = std::env::var("NORTH_RUST_OUTPUT") {
        use std::io::Write;
        std::fs::File::create_new(path)?.write_all(first.source.as_bytes())?;
    }
    assert_eq!(
        first.source,
        tokenizer
            .decode(&first.ids, false)
            .map_err(anyhow::Error::msg)?
    );
    syn::parse_file(&first.source)?;
    // Compare prompt processing in isolation. Both paths replay the last
    // prompt token. Synchronize before timing and after the hidden output.
    if repetitions > 0 {
        let chunk = session.prefill_chunk;
        let mut prefill = [vec![], vec![]];
        for i in 0..=repetitions {
            for j in 0..2 {
                let k = (i + j) % 2;
                session.prefill_chunk = [1, chunk][k];
                device.sync()?;
                let start = Instant::now();
                session.advance(prompt, prompt.len(), &mut 0)?;
                device.sync()?;
                if i > 0 {
                    prefill[k].push(start.elapsed());
                }
            }
        }
        session.prefill_chunk = chunk;
        for v in &mut prefill {
            v.sort();
        }
        println!(
            "prompt replay={:?} batched={:?}",
            prefill[0][repetitions / 2],
            prefill[1][repetitions / 2]
        );
    }
    let mut times = Vec::new();
    for _ in 0..repetitions {
        let start = Instant::now();
        let actual = session.generate_rust(prompt, limit)?;
        let elapsed = start.elapsed();
        ensure!(actual.ids == first.ids, "greedy output changed");
        times.push(elapsed);
        println!(
            "warm={elapsed:?} tok/s={:.2}",
            first.ids.len() as f64 / elapsed.as_secs_f64()
        );
    }
    if !times.is_empty() {
        times.sort();
        let median = times[times.len() / 2];
        println!(
            "median={median:?} end-to-end tok/s={:.2}",
            first.ids.len() as f64 / median.as_secs_f64()
        );
    }
    Ok(())
}
