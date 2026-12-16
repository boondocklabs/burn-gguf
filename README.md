# burn-gguf

*A standalone Rust library bringing GGUF quantization for inference and LoRA
training to [Burn](https://github.com/tracel-ai/burn).*

Model weights stay in their packed GGUF format. The library provides
[CubeCL kernels](src/kernel) for matrix multiplication and embedding lookup across
[GGUF quantization formats](src/quantized_format/gguf) such as Q4_K and Q6_K.

The library includes [model implementations](src/model) for North Mini Code,
Llama, Qwen3, and Qwen3.5 inference, plus LoRA training for North Mini Code and
Qwen2. North Mini Code is the reference model for the chat and training
workflows. Both use your own GGUF and tokenizer files.

## North Mini Code performance

![North Mini Code prefill and steady decode at 4K and 8K on an RTX 4090. burn-gguf reaches 13,762 and 12,516 tokens per second in prefill and 218.3 and 208.4 in decode. The chart compares llama.cpp, vLLM, and SGLang.](docs/images/north-mini-code-4090.png)

Warm-run medians at 4K and 8K prompt lengths. burn-gguf and llama.cpp use
Q4_K_M weights. vLLM and SGLang use W4A16 Marlin. On supported GPUs, burn-gguf
chat automatically selects the benchmark's FP8 dense prefill and Q8 experts.
See the [benchmark setup](BENCHMARKS.md#north-mini-code-on-rtx-4090).

## Examples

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
