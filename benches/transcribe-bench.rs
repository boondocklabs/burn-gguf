//! Paired, batch-one benchmark using the Nano checkpoint's tests/samples.json.
use anyhow::{Result, ensure};
use burn_gguf::model::transcribe::{TranscribeNano, TranscriptMode};
use clap::Parser;
use serde::Deserialize;
use std::{path::PathBuf, time::Instant};

#[path = "support/bench_device.rs"]
mod bench_device;

#[derive(Parser)]
struct Args {
    /// Directory with samples.json and audio/
    tests: PathBuf,
    first: PathBuf,
    second: PathBuf,
    /// Number of timed passes after one full warm-up pass
    #[arg(long, default_value_t = 2)]
    rounds: usize,
    /// Include auxiliary heads and word alignment in measured time
    #[arg(long)]
    timestamps: bool,
    #[arg(long, hide = true)]
    bench: bool,
}

#[derive(Deserialize)]
struct Manifest {
    samples: Vec<Sample>,
}
#[derive(Deserialize)]
struct Sample {
    sample_id: String,
    language: String,
    audio: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.rounds > 0, "expected at least one measured pass");
    let manifest: Manifest =
        serde_json::from_slice(&std::fs::read(args.tests.join("samples.json"))?)?;
    let mut clips = Vec::new();
    for sample in manifest.samples {
        let mut wav = hound::WavReader::open(args.tests.join(&sample.audio))?;
        let spec = wav.spec();
        ensure!(
            spec.sample_rate == 16000
                && spec.channels == 1
                && spec.bits_per_sample == 16
                && spec.sample_format == hound::SampleFormat::Int,
            "expected 16 kHz mono PCM16"
        );
        let pcm = wav
            .samples::<i16>()
            .map(|v| v.map(|x| x as f32 / 32768.))
            .collect::<Result<Vec<_>, _>>()?;
        clips.push((sample, pcm));
    }
    let runtime = bench_device::device(&std::env::var("BURN_GGUF_BENCH_DEVICE")?)?;
    let device = runtime.device();
    let mut models = Vec::new();
    for path in [&args.first, &args.second] {
        let t = Instant::now();
        let model = TranscribeNano::load(path, device)?;
        device.sync()?;
        eprintln!(
            "Loaded {} in {:.3}s",
            path.display(),
            t.elapsed().as_secs_f64()
        );
        models.push((path, model));
    }
    for pass in 0..=args.rounds {
        for (i, (sample, pcm)) in clips.iter().enumerate() {
            // Reverse the pair for each clip and on successive passes.
            let first = (pass + i) % 2;
            for j in [first, 1 - first] {
                let (path, model) = &models[j];
                let t = Instant::now();
                let lang = Some(sample.language.as_str());
                let (text, timing) = if args.timestamps {
                    let timed =
                        model.transcribe_with_timestamps(pcm, lang, TranscriptMode::Verbatim)?;
                    (
                        timed.text,
                        Some((timed.words, timed.unaligned_words, timed.refined)),
                    )
                } else {
                    (model.transcribe(pcm, lang, TranscriptMode::Verbatim)?, None)
                };
                device.sync()?;
                let elapsed = t.elapsed().as_secs_f64();
                let mut record = serde_json::json!({
                    "pass":pass,"model":path,"sample":sample.sample_id,"language":sample.language,
                    "audio_s":pcm.len() as f64/16000.,"elapsed_s":elapsed,"text":text
                });
                if let Some((words, unaligned, refined)) = timing {
                    record["words"] = serde_json::to_value(words)?;
                    record["unaligned_words"] = serde_json::to_value(unaligned)?;
                    record["refined"] = refined.into();
                }
                println!("{record}");
            }
        }
    }
    Ok(())
}
