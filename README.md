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

The burn-gguf run uses FP8 dense projections alongside Q8 experts, the same
precision policy chat selects automatically for North Mini Code on a supported
GPU. All four runs use 1,024-token prefill chunks, fixed token inputs, and CUDA
graph decode.

## Examples

### Chat with North Mini Code

Run on a host with the CUDA toolkit installed.

```sh
cargo run --locked --release --features chat-tui --bin chat -- \
  /path/to/North-Q4_K_M.gguf --tokenizer /path/to/tokenizer.json
```

![North Mini Code Q4_K_M in the chat TUI on an RTX 4090, showing 253.3 steady tokens per second and 0.09 seconds to first token on a warmed turn.](docs/images/chat-tui-4090.png)

See [chat options](CHAT.md) and [model compatibility](GGUF-COMPATIBILITY.md).

### Train a LoRA adapter

[`examples/north_lora.rs`](examples/north_lora.rs) trains North Mini Code to
route deployment incidents using a fictional project's runbook codes. The six
training examples are built in. Run both commands on CUDA with the same base
GGUF and tokenizer. Inference reloads the saved adapter and compares one-token
predictions on an incident held out from training.

```sh
model=/path/to/North-Q4_K_M.gguf
tokenizer=/path/to/tokenizer.json
cargo run --locked --release --example north_lora -- train "$model" "$tokenizer" triage.gguf
cargo run --locked --release --example north_lora -- infer "$model" "$tokenizer" triage.gguf \
  "Authentication failed after the CI runner credentials expired."
```

Train a North Mini Code adapter with the [sample dataset](examples/data/north-code-sample.jsonl).

```sh
cargo run --locked --release --features gguf-train --bin gguf-train -- \
  --model /path/to/North-Q4_K_M.gguf --tokenizer /path/to/tokenizer.json \
  --data examples/data/north-code-sample.jsonl --output ./north-run \
  --rank 8 --last-blocks 1 --steps 4 --max-seq-len 64
```

This writes the adapter to `north-run/adapter.gguf`.

### Library example

[`examples/north.rs`](examples/north.rs) loads North, renders a chat prompt,
and generates a short reply through the shared text session interface.

```sh
cargo run --locked --release --features chat-tui --example north -- \
  /path/to/North-Q4_K_M.gguf /path/to/tokenizer.json "Explain Rust lifetimes."
```

See [benchmarking](BENCHMARKS.md) for the portable Criterion suite.
