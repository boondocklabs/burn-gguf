# burn-gguf

*A standalone Rust library bringing GGUF quantization for inference and LoRA
training to [Burn](https://github.com/tracel-ai/burn).*

Model weights stay in their packed GGUF format. The library provides
[CubeCL kernels](src/kernel) for matrix multiplication and embedding lookup across
[GGUF quantization formats](src/quantized_format/gguf) such as Q4_K and Q6_K.

The library includes [model implementations](src/model) for North Mini Code,
Llama, Qwen3, Qwen3.5, Qwen4-35B-A3B, and Cohere Transcribe 2 Nano inference, plus LoRA training for North Mini Code and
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

### Qwen4-35B-A3B text inference

Use the sharded BF16 checkpoint with its `config.json` and a matching
Hugging Face `tokenizer.json`. For CUDA, run

```sh
cargo build --locked --release --features chat-tui --bin quantize --bin chat
target/release/quantize Qwen4-35B-A3B --profile qwen4-35b-a3b -o Qwen4-35B-A3B-Q4_0.gguf
target/release/chat Qwen4-35B-A3B-Q4_0.gguf \
  --tokenizer Qwen4-35B-A3B/tokenizer-compat/tokenizer.json --thinking off --prompt "What is 2 + 2?"
```

The burn-gguf profile keeps the 256 experts per layer in fused Q4_0 stacks
and uses Q8_0 for dense projections. The GPU holds about 19.68 GiB of weights.
Another 20.27 GiB of n-gram tables stay memory-mapped on the host. A local SSD
helps with random lookups. The KV cache grows with the prompt, so the full
checkpoint context length can exceed a 24 GiB card's capacity. CUDA prefill
uses chunks of up to 512 tokens. On the RTX 4090, auto mode and
`--prefill-precision fp8` cache E4M3 copies of eligible Q8_0 dense weights
for batches of at least 64 tokens. Routed projections use INT8 tensor cores
with block-scaled activations and unpack the existing Q4_0 experts on demand.
Use `--prefill-precision default` for the FP16 path with lower memory use.
Other backends retain 128-token chunks. Full attention stores keys and values
in F16 by default. Use `--kv-cache-type f32` for full precision. Decode
activations and DeltaNet state remain F32. CUDA sessions warm up on two
decode tokens and replay a graph through token 2,048. Longer contexts
use eager decode with the same cache.
Vision and multi-token prediction weights are omitted. See the
[RTX 4090 results](BENCHMARKS.md#qwen4-35b-a3b-on-rtx-4090).

### Speculative decoding with North Mini Code

Pair a North Mini Code GGUF and its tokenizer with
[CohereLabs/North-Mini-Code-1.0-dspark](https://huggingface.co/CohereLabs/North-Mini-Code-1.0-dspark).
Keep the drafter's `model.safetensors` and `config.json` together. To convert
the companion to Q8_0 and run the [example](examples/north_dspark.rs) on Metal, use

```sh
target/release/quantize /path/to/dspark --profile north-mini-code-dspark -o dspark.gguf
cargo run --locked --release --no-default-features --features metal \
  --example north_dspark -- north.gguf dspark.gguf /path/to/tokenizer.json "Write a Python palindrome test."
```

For CUDA, omit `--no-default-features --features metal`. To use the original
BF16 weights, replace `dspark.gguf` in the example with `/path/to/dspark`.

[DSpark::load](src/model/cohere/dspark.rs) borrows a loaded `NorthMiniCode`.
Call `generate(prompt_ids, limit, stop_ids)` for greedy decoding. The target
verifies up to seven proposals per block. The result includes target token IDs
and counts for proposals, comparisons and accepted tokens. A mismatch discards
the rest of that draft. `accepted / proposed` measures how much of the draft
was used, while `accepted / compared` excludes untested suffixes.
`accepted_by_position[i]` counts blocks with at least `i + 1` matches.
The combined prompt and generation limit must fit both the target context
and the drafter's 65,536 positions.

With CUDA graphs and a compatible target such as North Q4_K_M, DSpark
automatically chooses the verification width for seven-proposal drafts.
The budget excludes the first token, which comes from prefill.

| Decode budget | Available positions per target replay |
|---|---|
| Below 256 | 2 |
| 256–767 | 2, 4 |
| 768 or more | 1, 2, 4, 8 |

Call `draft.set_verification_width(2)?` to pin the previous default.
Widths 4 and 8 also disable adaptive scheduling. Shorter drafts use the
fixed width, initially two. Set the number of proposals independently with
`draft.set_draft_length(3)?` (1–7, default 7). The example accepts verification
width and draft length after the prompt, so `2 3` checks a three-token draft
two positions at a time. At width eight the target can check all seven
proposals and predict a bonus token in one replay. Each row uses the
same FP32 projection arithmetic and attention reduction order as single-token
decode. Prompt prefill keeps its configured precision. The draft and target
graphs share the target's input embedding weights in GPU memory. Tokenization
runs once on the host. At fixed width each verifier replay reads the draft IDs on the GPU,
then returns the draft and predicted IDs together for the host to compare.
The verifier commits only the matching prefix and the target's next token.
Other backends and unsupported target formats verify one position at a time.
Both paths use the configured draft length without confidence-based pruning.

Adaptive verification pre-captures the eligible graphs, reads draft IDs,
probabilities and top-two margins together once per block, then chooses a graph using
the remaining budget and recent matches by position. Verifier replays
return only predictions in this mode. `verification_counts` reports calls
at widths 1, 2, 4 and 8 in that order. Use `draft.set_adaptive_verification(false)`
to keep the configured fixed width and `true` to resume automatic selection.
The cost estimates were tuned on an RTX 4090.
Early stopping can leave too little work to recover the capture cost.

For aligned CUDA Q4_K gate/up projections with eight routes per token,
four- and eight-position batches pair routes with the same expert ID
across the whole batch. Set `BURN_GGUF_CUDA_EXPERT_REUSE=0` before
startup to disable pairing, or `=1` to include width two. See the
[verification benchmarks](docs/north-dspark-verification.md).

CUDA decode and verification can project queries, keys and values in a
single launch for up to eight positions. This path supports Q4_K queries
and keys with Q4_K or Q6_K values and keeps the FP32 dot product order.

During CUDA decode with eight selected experts and FP32 Q4_K or Q6_K
matrix-vector products, the down projection also weights and sums the
expert outputs. Two warps share eight rounded products per output element
and add them in route order. Multi-token prompt prefill and unsupported
layouts keep separate projection and reduction kernels.

The original companion stores BF16 weights. The Q8_0 profile reduces their
size. Both use FP32 activations for draft projections. The target's FP8
prefill option is independent of the companion format.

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
