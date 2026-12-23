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
    #[cfg(feature = "cpu")]
    /// Select the Flex CPU backend.
    #[arg(long)]
    cpu: bool,
    /// Emit JSON lines for the optional intermediate CTC draft and final transcript.
    #[arg(long, conflicts_with = "timestamps")]
    draft: bool,
    /// Stream lower blocks in chunks (multiple of 80 ms).
    #[arg(long, requires = "draft")]
    chunk_ms: Option<usize>,
    /// Decode accumulated streaming rows every N chunks and at the last chunk.
    #[arg(long, requires = "chunk_ms")]
    decode_every: Option<std::num::NonZeroUsize>,
    /// Number of CTC candidates verified together per decoder pass (default greedy).
    #[arg(long, requires = "chunk_ms")]
    verify_width: Option<usize>,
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
    #[cfg(not(feature = "cpu"))]
    let device = Device::default();
    #[cfg(feature = "cpu")]
    let device = if args.cpu {
        Device::flex()
    } else {
        Device::default()
    };
    let model = TranscribeNano::load(args.model, &device)?;
    let mode = if args.clean {
        TranscriptMode::Clean
    } else {
        TranscriptMode::Verbatim
    };
    if args.draft {
        let start = std::time::Instant::now();
        let text = if let Some(ms) = args.chunk_ms.filter(|_| model.draft_block().is_some()) {
            let mut stream = model.draft_stream(ms)?;
            let chunks = pcm.chunks(ms * 16);
            let count = chunks.len();
            for (index, chunk) in chunks.enumerate() {
                let draft = stream.push(chunk)?;
                let audio_ms = ((index + 1) * ms).min(pcm.len() / 16);
                println!(
                    "{}",
                    serde_json::json!({"draft":draft,"audio_ms":audio_ms,"elapsed_ms":start.elapsed().as_millis()})
                );
                if args
                    .decode_every
                    .is_some_and(|n| (index + 1) % n.get() == 0 || index + 1 == count)
                {
                    let correction = stream.decode(
                        args.language.as_deref(),
                        mode,
                        args.verify_width.unwrap_or(0),
                    )?;
                    println!(
                        "{}",
                        serde_json::json!({"correction":correction,"audio_ms":audio_ms,"elapsed_ms":start.elapsed().as_millis()})
                    );
                }
            }
            if let Some(width) = args.verify_width {
                let result = stream.finalize(&pcm, args.language.as_deref(), mode, width)?;
                println!(
                    "{}",
                    serde_json::json!({"final":result.text,"verification":result,"elapsed_ms":start.elapsed().as_millis()})
                );
                return Ok(());
            }
            model.transcribe(&pcm, args.language.as_deref(), mode)?
        } else {
            model.transcribe_with_draft(&pcm, args.language.as_deref(), mode, |draft| {
                println!(
                    "{}",
                    serde_json::json!({"draft":draft,"elapsed_ms":start.elapsed().as_millis()})
                );
            })?
        };
        println!(
            "{}",
            serde_json::json!({"final":text,"elapsed_ms":start.elapsed().as_millis()})
        );
        return Ok(());
    }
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
