# burn-gguf

*A standalone Rust library bringing GGUF quantization for inference and LoRA
training to [Burn](https://github.com/tracel-ai/burn).*

Model weights stay in their packed GGUF format. The library provides
[CubeCL kernels](src/kernel) for matrix multiplication and embedding lookup across
[GGUF quantization formats](src/quantized_format/gguf) such as Q4_K and Q6_K.

The library includes [model implementations](src/model) for North Mini Code,
Llama, Qwen3, Qwen3.5, and Cohere Transcribe 2 Nano inference, plus LoRA training for North Mini Code and
Qwen2. North Mini Code is the reference model for the chat and training
workflows. Both use your own GGUF and tokenizer files.

## North Mini Code performance

![Grouped bars comparing burn-gguf, llama.cpp, vLLM, and SGLang prefill and steady decode throughput at 1K, 4K, 8K, and 16K prompts on an RTX 4090.](docs/images/north-mini-code-4090.png)

Warm-run medians at 1K, 4K, 8K, and 16K prompt lengths. burn-gguf and llama.cpp use
Q4_K_M weights. vLLM and SGLang use W4A16 Marlin. On supported GPUs, burn-gguf
chat automatically selects the benchmark's FP8 dense prefill and Q8 experts.
See the [benchmark setup and full results](BENCHMARKS.md#north-mini-code-on-rtx-4090).

## Examples

### Convert safetensors to GGUF

The `quantize` binary selects a [JSON profile](profiles/) from the checkpoint's
tensor names. It reads either `model.safetensors` or a sharded checkpoint with
`model.safetensors.index.json`. Choose a new output path for each conversion.

```sh
cargo build --locked --release --no-default-features --features metal --bin quantize
target/release/quantize --list-profiles
target/release/quantize /path/to/nano -o nano.gguf
target/release/quantize /path/to/north --profile north-mini-code -o north.gguf
```

For a CUDA build, omit `--no-default-features --features metal`. Conversion runs
on the CPU. To customize quantization or metadata, copy a profile and pass its
path with `--profile ./custom.json`.

### Transcribe speech with Cohere Transcribe 2 Nano

Enable `speech` to use [TranscribeNano](src/model/transcribe/mod.rs) with
[the original checkpoint](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).
Keep `model.safetensors`, `tokenizer.json` and `alignment_tokenizer/tokenizer.json`
in the checkpoint directory for conversion. The resulting GGUF embeds both
tokenizers and includes the CTC and word boundary heads. The example also accepts the original checkpoint directory.

For a mono 16-bit PCM WAV at 16 kHz (20 ms to 35 seconds), run on Metal with

```sh
cargo run --locked --release --no-default-features --features metal,speech \
  --example transcribe -- nano.gguf clip.wav --language en
```

For CUDA, replace `--no-default-features --features metal,speech` with
`--features speech`. Nano GGUF selects fused decoding, graph replay and
packed matrix kernels by CubeCL device capabilities. Set
`BURN_GGUF_NANO_EXECUTION=graph` to require replay with FP32 projections.
See the [Metal and CUDA benchmarks](BENCHMARKS.md#transcribe-2-nano-on-metal-and-cuda)
for all modes.

Omit `--language` for automatic language detection.
Add `--clean` to remove disfluencies. The default is verbatim transcription.
The library accepts normalized mono samples as `&[f32]`. Split longer recordings
before calling it.

Add `--timestamps` to emit JSON with the transcript and word times in seconds.
For example, the first word of a result might look like
`{"text":"Congress","start":0.47,"end":0.89}`. The Rust method
`TranscribeNano::transcribe_with_timestamps` returns a `TimedTranscript`.
Chinese and Japanese use tokenizer pieces. Characters represented only by
byte fallback tokens appear in `unaligned_words`. Standalone punctuation stays
in the transcript without a timestamp.

The CTC head aligns labels to audio. The boundary head refines the times on a
10 ms grid. If the constraints cannot be met, `refined` is false and the
result uses CTC times or lists words in `unaligned_words` when there are too
few frames. Plain `transcribe` skips both heads. Older text-only GGUFs still
work for plain transcription. Reconvert from the original files to add timing.

### Chat with North Mini Code

From the repository root, run with the
[UD-Q4_K_M GGUF](https://huggingface.co/unsloth/North-Mini-Code-1.0-GGUF/blob/e306bb4bf0df610f5471d97a01de2b6e0b24d356/North-Mini-Code-1.0-UD-Q4_K_M.gguf)
and [matching tokenizer](https://huggingface.co/CohereLabs/North-Mini-Code-1.0/resolve/d11e61a842617a22dc328552fa5bb86231ee4f37/tokenizer.json).
The reference setup is Linux with CUDA Toolkit 13.1 and an RTX 4090 (24 GB).

```sh
cargo run --locked --release --features chat-tui --bin chat -- \
  /path/to/North-Mini-Code-1.0-UD-Q4_K_M.gguf --tokenizer /path/to/tokenizer.json
```

![North Mini Code Q4_K_M in the chat TUI on an RTX 4090, showing 253.3 steady tokens per second and 0.09 seconds to first token on a warmed turn.](docs/images/chat-tui-4090.png)

The screenshot shows a warmed 33-token reply to a short prompt.
See [chat options](CHAT.md) and [model compatibility](GGUF-COMPATIBILITY.md).

### Train a LoRA adapter

Train and reload an adapter for a fictional project's incident-routing codes
with [six built-in training examples](examples/north_lora.rs).

```sh
model=/path/to/North-Mini-Code-1.0-UD-Q4_K_M.gguf
tokenizer=/path/to/tokenizer.json
cargo run --locked --release --example north_lora -- train "$model" "$tokenizer" triage.gguf
cargo run --locked --release --example north_lora -- infer "$model" "$tokenizer" triage.gguf \
  "Authentication failed after the CI runner credentials expired."
```

In the 4090 smoke test, the base model predicted `1` for this held-out incident
and the reloaded adapter predicted the expected `731`. See [training with your own data](TRAINING.md).

### Library example

See [using burn-gguf in a Rust project](INTEGRATION.md) for the Cargo dependency,
workspace patches, and a minimal model loader. The
[`north` example](examples/north.rs) renders a chat prompt and generates a reply.

```sh
cargo run --locked --release --features chat-tui --example north -- \
  /path/to/North-Mini-Code-1.0-UD-Q4_K_M.gguf /path/to/tokenizer.json "Explain Rust lifetimes."
```
