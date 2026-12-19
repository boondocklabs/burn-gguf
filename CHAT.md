# Terminal chat

Start with local North Mini Code files:

```sh
cargo run --locked --release --features chat-tui --bin chat -- \
  /path/to/North-Q4_K_M.gguf --tokenizer /path/to/tokenizer.json
```

Add `--prompt TEXT` to print a single reply and exit. Progress goes to
standard error. Use `--temperature 0` for greedy generation and
`--max-tokens N` to cap the reply. North Mini Code supports
`--thinking auto|on|off`.

Chat defaults to `--prefill-precision auto`. On an FP8-capable CUDA GPU with
North Mini Code, this caches E4M3 dense weights for prompt chunks of 64 tokens
or more. Routed experts use Q8 tensor cores. Single-token decode uses the
original GGUF weights and CUDA graphs. Use `--prefill-precision default` to
skip the FP8 cache, which adds about 1 GiB of VRAM with Q4_K_M on an RTX 4090.

In the interactive terminal, Enter sends a message, Alt-Enter inserts a
newline, Esc stops the current reply, Ctrl-N starts a new conversation, and
Ctrl-C exits. F2 toggles thinking for models that support it.

Assistant replies render Markdown with headings, lists, tables, links, and
code blocks. Use `--prompt` to print the original Markdown to standard output.

North Mini Code uses CubeCL graph replay on both CUDA and native Metal when
shared attention is available. Chat reuses the KV cache for matching prompt
tokens across turns and captures a new graph for the next reply. If a prompt
edit needs keys already evicted by a sliding window, chat rebuilds the cache.
The footer reports steady decode speed after warm-up, compilation,
autotuning, and the first replay of each capture. It reports time to first
token (TTFT) separately.

![North Mini Code Q4_K_M in the chat TUI on an RTX 4090. The warmed reply shows 253.3 steady tokens per second, 0.09 seconds to first token, and zero cached prompt tokens.](docs/images/chat-tui-4090.png)

You can also select a Hub checkpoint with `OWNER/REPO:QUANT` or specify
`--hf-repo OWNER/REPO --hf-file FILE.gguf`. Use `--offline` to require cached
files and `--download-only` to resolve or download files without loading the
model. `chat --help` lists the tokenizer, revision, cache, and sampling flags.
