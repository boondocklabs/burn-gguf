# Benchmarks

Run from the repository root. The portable Criterion suite works with the
compiled CubeCL backend. It separates model loading from kernel timing and
uses device timestamps for kernel measurements.

```sh
cargo bench --locked --features kernel-bench --bench portable
cargo bench --locked --features kernel-bench --bench portable -- matmul_activations
```

For Metal, build with `--no-default-features --features metal,kernel-bench`.
For Vulkan, build with `--no-default-features --features vulkan,kernel-bench`.
Set `BURN_GGUF_BENCH_DEVICE` to `cuda`, `metal`, or `vulkan` if multiple
backends are compiled. Use a Criterion filter for the kernel under study.

## North Mini Code on RTX 4090

The [README chart](README.md#north-mini-code-performance) shows warm-run
medians at 1,024, 4,096, 8,192, and 16,384 prompt tokens. Each engine runs one
request at a time with fixed prompt tokens, 1,024-token prefill chunks, and CUDA
graph decode. Each warm run feeds the same 104 decode tokens and times the
last 96 steps, including logits readback.
The TUI screenshot uses a separate, short interactive prompt.

| Engine | Tested configuration |
| --- | --- |
| burn-gguf | Q4_K_M GGUF, FP8 dense prefill, Q8 routed prefill, F16 KV cache |
| llama.cpp | Build 12525 (`edec462cc`), same Q4_K_M GGUF |
| vLLM | 0.35.0, W4A16 Marlin, BF16, `FULL_AND_PIECEWISE` graphs |
| SGLang | 1.0.0, same W4A16 Marlin checkpoint, CUDA graphs |

The archived benchmark GGUF is 17.31 GiB (SHA-256
`6a8888fc675f91b2b12d5f6d6decaa91269750cd05844883300c90c6adfda155`). The
quickstart links a public UD-Q4_K_M variant of the same base model.

### Five-prompt sweep

Each cell shows prefill / steady decode in tok/s. The sweep used the same
fixed decode sequence, a 1,024-token prefill cap, and one warm-up trial per
prompt length. Medians use three timed trials for llama.cpp and four for each
other engine. The 128-token input is a prefix of the 1,024-token fixture.
SGLang captured prefill graphs at 128 and 1,024 tokens. vLLM kept capture
sizes of 1 and 1,024 tokens.

| Prompt tokens | burn-gguf | llama.cpp | vLLM | SGLang |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 6,111 / 248.1 | 5,057 / 252.3 | 2,212 / 166.5 | 6,678 / 162.2 |
| 1,024 | 15,456 / 239.5 | 14,265 / 240.7 | 15,718 / 151.6 | 15,765 / 161.3 |
| 4,096 | 13,773 / 218.4 | 13,819 / 213.5 | 13,792 / 99.9 | 14,128 / 155.5 |
| 8,192 | 12,536 / 209.6 | 12,368 / 198.7 | 12,565 / 98.4 | 12,465 / 151.5 |
| 16,384 | 11,309 / 193.6 | 10,040 / 167.9 | 11,427 / 96.4 | 11,232 / 146.8 |

The comparison used engine-specific harnesses and fixed token fixtures. For a
local burn-gguf check, the in-tree Criterion target accepts your own
`prompt.bin` and `generated.bin` as little-endian `u32` token IDs. It times a
16-token decode window.

```sh
BURN_GGUF_BENCH_DEVICE=cuda \
BURN_GGUF_BENCH_NORTH_MODEL=/path/to/North-Mini-Code-1.0-UD-Q4_K_M.gguf \
BURN_GGUF_BENCH_NORTH_IDS=/path/to/token-fixtures \
BURN_GGUF_BENCH_PREFILL_CHUNK=1024 \
cargo bench --locked --bench gguf -- gpu/north/inference
```
