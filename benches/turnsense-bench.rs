//! Warm end-to-end classifier benchmark. Each timed prediction includes tokenization and readback.
use burn_gguf::{GgufLoader, model::turnsense::TurnSense};
use std::{hint::black_box, time::Instant};

#[path = "support/bench_device.rs"]
mod bench_device;

fn main() -> anyhow::Result<()> {
    let mut args: Vec<_> = std::env::args().collect();
    if args.last().is_some_and(|arg| arg == "--bench") {
        args.pop();
    }
    anyhow::ensure!(
        args.len() >= 5,
        "usage: turnsense-bench MODEL.gguf SAMPLES WARMUPS TEXT [TEXT ...]"
    );
    let rounds: usize = args[2].parse()?;
    let warmups: usize = args[3].parse()?;
    anyhow::ensure!(rounds > 0, "expected at least one measured prediction");
    let texts = &args[4..];
    let t = Instant::now();
    let runtime = bench_device::device(&std::env::var("BURN_GGUF_BENCH_DEVICE")?)?;
    let device = runtime.device();
    let loader = GgufLoader::open(&args[1])?;
    let model = TurnSense::load(&loader, device)?;
    device.sync()?;
    println!("load,0,{:.6},0,0", t.elapsed().as_secs_f64() * 1000.);
    let predict = |index: usize, phase: &str| -> anyhow::Result<()> {
        let start = Instant::now();
        let result = black_box(model.classify_text(black_box(&texts[index]))?);
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        if phase != "warmup" {
            println!(
                "{phase},{index},{elapsed:.6},{:.9},{}",
                result.prob_eou,
                u8::from(result.is_end_of_utterance())
            );
        }
        Ok(())
    };
    predict(0, "first")?;
    for (index, text) in texts.iter().enumerate() {
        println!("tokens,{index},0,{},0", model.tokenize(text)?.len());
    }
    for i in 0..warmups {
        predict(i % texts.len(), "warmup")?;
    }
    for i in 0..rounds {
        predict(i % texts.len(), "steady")?;
    }
    Ok(())
}
