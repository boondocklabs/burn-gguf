//! Batch-one streaming comparison. Warm each width before alternating timed runs.
use anyhow::{Result, ensure};
use burn_gguf::{
    burn::tensor::Device,
    model::transcribe::{TranscribeNano, TranscriptMode},
};
use clap::Parser;
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    model: PathBuf,
    /// Mono 16-bit PCM WAV at 16 kHz
    audio: PathBuf,
    #[arg(long, default_value_t = 320)]
    chunk_ms: usize,
    #[arg(long, default_value_t = 4)]
    decode_every: usize,
    #[arg(long, default_value_t = 4)]
    width: usize,
    #[arg(long, default_value_t = 3)]
    rounds: usize,
    #[arg(long, default_value = "en")]
    language: String,
    #[arg(long, hide = true)]
    bench: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.decode_every > 0 && (1..=64).contains(&args.width) && args.rounds > 0,
        "invalid interval, width or rounds"
    );
    let mut wav = hound::WavReader::open(&args.audio)?;
    let spec = wav.spec();
    ensure!(
        spec.channels == 1
            && spec.sample_rate == 16000
            && spec.bits_per_sample == 16
            && spec.sample_format == hound::SampleFormat::Int,
        "expected mono 16-bit PCM at 16 kHz"
    );
    let pcm = wav
        .samples::<i16>()
        .map(|s| s.map(|v| v as f32 / 32768.))
        .collect::<Result<Vec<_>, _>>()?;
    let device = Device::default();
    eprintln!("Device {device:?}");
    let model = TranscribeNano::load(&args.model, &device)?;
    let lang = Some(args.language.as_str());
    let mode = TranscriptMode::Verbatim;
    let mut reference = None;
    for round in 0..=args.rounds {
        let mut widths = [0, args.width];
        if round % 2 == 1 {
            widths.reverse();
        }
        for width in widths {
            device.sync()?;
            let start = Instant::now();
            let mut stream = model.draft_stream(args.chunk_ms)?;
            let chunks = pcm.chunks(args.chunk_ms * 16);
            let count = chunks.len();
            let mut corrections = vec![];
            let mut update_ms = 0.;
            for (i, chunk) in chunks.enumerate() {
                stream.push(chunk)?;
                if (i + 1) % args.decode_every == 0 || i + 1 == count {
                    let t = Instant::now();
                    corrections.push(stream.decode(lang, mode, width)?);
                    update_ms += t.elapsed().as_secs_f64() * 1000.;
                }
            }
            let streaming_ms = start.elapsed().as_secs_f64() * 1000.;
            let result = stream.finalize(&pcm, lang, mode, width)?;
            device.sync()?;
            let total_ms = start.elapsed().as_secs_f64() * 1000.;
            let ids = corrections
                .iter()
                .chain([&result])
                .map(|c| c.ids.clone())
                .collect::<Vec<_>>();
            let matches = reference.get_or_insert_with(|| ids.clone()) == &ids;
            println!(
                "{}",
                serde_json::json!({
                    "round": round,
                    "width": width,
                    "matches": matches,
                    "streaming_ms": streaming_ms,
                    "update_ms": update_ms,
                    "total_ms": total_ms,
                    "corrections": corrections,
                    "final": result,
                })
            );
        }
    }
    Ok(())
}
