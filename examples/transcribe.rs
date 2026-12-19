use anyhow::{Result, ensure};
use burn_gguf::{
    burn::tensor::Device,
    model::transcribe::{TranscribeNano, TranscriptMode},
};
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    /// Nano GGUF file or directory containing model.safetensors and tokenizer.json
    model: PathBuf,
    /// Mono 16-bit PCM WAV at 16 kHz
    audio: PathBuf,
    /// Language code such as en, or omit for automatic detection
    #[arg(long)]
    language: Option<String>,
    #[arg(long)]
    clean: bool,
    /// Emit JSON with word start and end times in seconds
    #[arg(long)]
    timestamps: bool,
}
fn main() -> Result<()> {
    let args = Args::parse();
    let mut reader = hound::WavReader::open(args.audio)?;
    let spec = reader.spec();
    ensure!(
        spec.channels == 1
            && spec.sample_rate == 16000
            && spec.bits_per_sample == 16
            && spec.sample_format == hound::SampleFormat::Int,
        "expected mono 16-bit PCM WAV at 16 kHz"
    );
    let pcm = reader
        .samples::<i16>()
        .map(|x| x.map(|v| v as f32 / 32768.))
        .collect::<Result<Vec<_>, _>>()?;
    let device = Device::default();
    let model = TranscribeNano::load(args.model, &device)?;
    let mode = if args.clean {
        TranscriptMode::Clean
    } else {
        TranscriptMode::Verbatim
    };
    if args.timestamps {
        let result = model.transcribe_with_timestamps(&pcm, args.language.as_deref(), mode)?;
        println!("{}", serde_json::to_string(&result)?);
        return Ok(());
    }
    println!(
        "{}",
        model.transcribe(&pcm, args.language.as_deref(), mode)?
    );
    Ok(())
}
