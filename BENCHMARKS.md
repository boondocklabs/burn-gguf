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

## Transcribe 2 Nano on Metal and CUDA

Use the [Cohere Nano snapshot](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
including `alignment_tokenizer/tokenizer.json`, `tests/samples.json` and `tests/audio/`. Set `nano` to that directory.
Build the [converter](README.md#convert-safetensors-to-gguf) first.

```sh
sed 's/"matrix": "Q8_0"/"matrix": "Q4_K"/' profiles/transcribe-2-nano.json > nano-q4.json
target/release/quantize "$nano" -o nano-q8.gguf
target/release/quantize "$nano" --profile nano-q4.json -o nano-q4.gguf
BURN_GGUF_BENCH_DEVICE=metal cargo bench --locked --no-default-features \
  --features metal,speech,chat-tui --bench transcribe-bench -- \
  "$nano/tests" nano-q8.gguf nano-q4.gguf > nano.jsonl
python3 benches/score_transcribe.py "$nano/tests/samples.json" nano.jsonl
```

Add `--timestamps` after the two GGUF paths to include CTC alignment and word
boundary refinement in the measured time. Each JSON record then includes
`words`, `unaligned_words` and `refined`. The rates below use text-only decoding.

The benchmark preloads mono 16 kHz WAV samples and both GGUFs. Each clip runs
alone with its supplied language and greedy verbatim decoding. Pass zero warms
both models. Two timed passes alternate model order by clip and reverse it on
the second pass. Wall time includes log-Mel preprocessing, recognition, text
decoding and device synchronization. It excludes file reads and model loading.

The scorer compares against the dataset's `reference` field. It case-folds,
normalizes to Unicode NFC and removes punctuation. Character error rate (CER)
also ignores whitespace. Word error rate (WER) splits on whitespace and
excludes Japanese and Chinese. Both rates sum edit counts across clips and
divide by the total reference length. No number or abbreviation expansion is
applied.

Set `BURN_GGUF_NANO_EXECUTION` before loading a GGUF. The default `auto`
uses fused decoding on supported CubeCL planes and attempts graph replay.
If capture fails, decoding continues with fused steps. Multi-frame projections
use FP16 operands and FP32 accumulation where supported, including 16×8×16
and 8×8×8 cooperative matrices. Use `graph` to require capture with FP32
projections, `fused` to skip capture with FP32 projections, or `reference` for
the original eager path. The older `BURN_GGUF_NANO_CUDA` variable remains
a fallback. These settings leave safetensors inference unchanged.

### Apple M3 Pro results

Native Metal, optimized build, 28 FLEURS clips from the Nano snapshot (two
per language, 488.4 seconds total). The earlier eager run and the new
`auto` run used the same files. The M3 Pro supports 8×8×8 cooperative
matrices for packed multi-frame projections.

| Format | GGUF size | Eager | Auto | Auto time per pass | Speedup | CER, 14 languages | WER, 12 languages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 452.7 MiB | 13.79× | 75.88× | 6.44 s | 5.50× | 7.18% | 11.53% |
| Q4_K | 242.0 MiB | 11.16× | 86.45× | 5.65 s | 7.75× | 7.30% | 11.39% |

Throughput is measured relative to real time. Q4_K was faster in all 56
timed pairs with `auto`. All 112 timed transcripts matched the eager outputs
for their respective formats exactly. The two formats agreed on 21 of 28 clips after CER normalization.
Q4_K made five more character edits and one fewer word edit per pass.
This small sample does not establish a consistent accuracy advantage.

Both formats repeated a sentence on `pt_br-1829__row_000739`, accounting for
139 character edits each. Excluding only that clip gives 3.97% CER for Q8_0
and 4.10% for Q4_K. The table includes all clips.

### Decoder replay and single-row RMSNorm

Starting from `b658368`, we tested two more changes in `auto` with the same
28 clips, a warm-up and two timed passes per run. Each GPU ran one build
at a time. The last column gives the range of two runs with both changes.
All timed transcripts matched the baseline for their format.

| GPU | Format | Baseline | RMSNorm alone | RMSNorm and four-step replay |
| --- | --- | ---: | ---: | ---: |
| RTX 4090 | Q8_0 | 325.79× | 335.70× | 347.09–350.70× |
| RTX 4090 | Q4_K | 353.73× | 358.63× | 368.68–368.69× |
| RTX 4080 | Q8_0 | 287.02× | 299.67× | 296.73–297.97× |
| RTX 4080 | Q4_K | 326.30× | 334.48× | 327.16–328.07× |

For a single 1,024-element row, CubeCL keeps the input values in registers
across the RMSNorm reduction. With just this change, summed RMSNorm time
on the English clip across both formats fell from 4.69 to 2.97 ms on the
4090 and from 4.41 to 2.78 ms on the 4080.

A CubeCL kernel feeds the next token and position into the next graph
replay. The host checks for EOS every four steps and discards up to three
extra predictions. CUPTI recorded 10 history reads per format on the English
clip instead of 39 scalar reads during replay, plus two unchanged eager
reads. Each history read transfers 2 KiB. The tradeoff favored the 4090.
The 4080 was fastest with RMSNorm alone, and its combined Q4_K gain over
baseline was below 1%. An eight-step replay experiment without the RMSNorm
change yielded no consistent improvement.

The combined build also ran on the M3 Pro at 83.30× for Q8_0 and 93.06×
for Q4_K. All 112 timed outputs matched the earlier Metal run. This was
a separate validation run without a paired Metal baseline.

### Matched RTX 4080 and 4090 profile

Both hosts ran `auto` at `6b17e76` and then the same CubeCL changes on top
of that commit. The optimized build uses the decoder's fused RMSNorm for
multi-frame inputs and a packed Q8_0 matrix-vector kernel for one-token
projections. Each lane reads four signed weights and accumulates in FP32.
Both changes use device capabilities and retain the generic fallback.

| GPU | Format | Baseline | Optimized | Throughput gain |
| --- | --- | ---: | ---: | ---: |
| RTX 4090 | Q8_0 | 263.10× | 327.39× | +24.4% |
| RTX 4090 | Q4_K | 302.33× | 353.91× | +17.1% |
| RTX 4080 | Q8_0 | 232.35× | 283.82× | +22.2% |
| RTX 4080 | Q4_K | 272.02× | 320.81× | +17.9% |

Each measurement covers two timed passes after warm-up with alternating
model order. All 112 timed outputs on each GPU matched the corresponding
baseline transcripts. Host CPUs, drivers and CUDA toolkits differ, so the
ratios describe these two systems.

In separate synchronized baseline runs, the 4090 spent about 29 ms per
clip in encoder input upload, encoder and bridge versus 34 ms on the 4080.
Q4_K graph replay including token readback averaged 18.38 ms on the 4090
and 18.26 ms on the 4080. Q8_0 replay took 26.95 and 29.13 ms respectively.
These stage timers add synchronization and are excluded from throughput.

CUPTI kernel activity on the English clip below explains why Q4_K decode
scales poorly. The 4090 saved 0.41 ms on graph matrix-vector kernels
(4.28 vs 4.69 ms), but spent 0.12 ms more in RMSNorm and 0.07 ms more
in binary operations. Attention partition and merge took about 1.6 ms
on either GPU. Total Q4_K graph kernel time was 8.82 vs 9.02 ms.

The optimized build removed 499 kernel launches before graph replay per
format on each GPU. On the 4090 the summed kernel time outside the graphs
only fell from 22.61 to 21.57 ms across both formats. Much of the benefit
came from shorter gaps between kernels. Q8_0 graph kernel time fell from
13.06 to 10.45 ms on the 4090 and from 14.51 to 11.98 ms on the 4080.
Q4_K graph kernel time stayed nearly flat at 8.84 and 8.97 ms respectively.
These sums exclude host work and gaps between kernels.

### GeForce RTX 4090 results

Ryzen 9 5950X, GeForce RTX 4090 (450 W power limit), Linux x86-64,
driver 595.104.02, CUDA Toolkit 13.1, commit `8def33f`. Both GGUFs, the
manifest and the audio files matched the Metal benchmark inputs by SHA-256.

| Mode | Q8_0 mean time | Q8_0 real-time multiple | Q4_K mean time | Q4_K real-time multiple |
| --- | ---: | ---: | ---: | ---: |
| `reference` | 12.80 s | 38.15× | 13.19 s | 37.02× |
| `fused` | 3.48 s | 140.47× | 3.98 s | 122.63× |
| `graph` | 2.20 s | 221.93× | 2.47 s | 198.08× |
| `auto` (default) | 1.84 s | 265.56× | 1.61 s | 304.07× |

Mean times cover one 488.4-second pass. Compared with `reference`, `auto`
was 6.96× faster for Q8_0 and 8.21× faster for Q4_K. Q8_0 led in the three
FP32 modes. With mixed-precision prefill enabled, Q4_K delivered 14.5%
higher throughput and finished first in all 56 timed pairs.

All 448 timed transcripts across the four modes matched the corresponding
Metal and RTX 4080 `auto` outputs for the same format. Q8_0 scored 7.18% CER
and 11.53% WER. Q4_K scored 7.30% CER and 11.39% WER.

### GeForce RTX 4080 results

The tables below use the same 28 clips as Metal.

| Mode | Decoder | Multi-frame projections | Q8_0 | Q4_K |
| --- | --- | --- | ---: | ---: |
| `reference` | Original eager | FP32 | 31.87× | 30.38× |
| `fused` | Fixed cache, fused CubeCL ops | FP32 | 101.89× | 85.42× |
| `graph` | Fused with replay | FP32 | 170.71× | 140.57× |
| `auto` (default) | Fused with replay | FP16 tensor cores where supported | 230.78× | 268.69× |

Throughput is audio seconds per wall-clock second. The first two prompt tokens
warm the decoder. One graph is captured per clip, with a 512-slot self-attention
cache per layer. Input token and position buffers are refreshed before replay.
Timed runs include this setup, the full encoder and scalar readback for greedy
decoding. The original GGUF matrices stay packed. The tensor-core path uses
CubeCL mixed-precision matrix multiplication with FP32 accumulation. Single-token
projections stay FP32.

The default took 2.12 s for Q8_0 and 1.82 s for Q4_K per 488.4 s pass,
7.24× and 8.85× faster than the respective reference runs. The
two formats produced the same transcripts as their respective reference runs
on this dataset. Mixed precision can change outputs on other recordings.
Use `graph` to retain FP32 projections or `fused` to disable capture as well.

#### Nsight Systems profile

For the 10.02 s English clip `en_us-1671__row_000110`, trace the benchmark
executable with `nsys profile --trace=cuda --sample=none --cpuctxsw=none
--cuda-graph-trace=node --export=sqlite`. Use a manifest containing just that
sample and `--rounds 1`. The figures below cover both formats together, starting
at the third 513,024-byte host-to-device Mel upload (1,002 × 128 FP32 values)
to exclude loading, autotuning and the two warm-up transcriptions.

| Path | GPU kernels | Direct kernel launches | Graph launches | Sum of GPU kernel times |
| --- | ---: | ---: | ---: | ---: |
| Original | 29,780 | 29,780 | 0 | 154.24 ms |
| Fused with graph replay | 11,418 | 4,046 | 78 | 122.70 ms |
| Fused with replay and tensor cores | 11,756 | 4,384 | 78 | 50.94 ms |

The fused kernel normalizes Q and K, applies Nano's split-half rotary positions
and appends KV in one launch per decoder layer. Grouped attention reads the
four KV heads directly. After replay reduced host dispatch, the eight largest
packed matrix kernels still consumed about 89 ms. Switching multi-frame
projections to CubeCL tensor cores cut total GPU time even with additional
split-K reductions. Kernel time excludes gaps between launches. Throughput
above was measured separately without the profiler.

#### Reproducing the comparison

The RTX 4080 used Linux x86-64, driver 620.70.10, CUDA Toolkit 13.5 and a
320 W power limit. The pinned cudarc release supported bindings through CUDA
13.4, so the 4080 run selected those bindings explicitly. The RTX 4090 used
the installed CUDA 13.1 toolkit without an override. Run each mode separately
with the same files and scoring script as above.

```sh
# For the RTX 4080 setup with CUDA 13.5 only, uncomment the next line.
# export CUDARC_CUDA_VERSION=13040
export BURN_GGUF_BENCH_DEVICE=cuda
for mode in reference fused graph auto; do
  BURN_GGUF_NANO_EXECUTION="$mode" \
    cargo bench --locked --features speech --bench transcribe-bench -- \
      "$nano/tests" nano-q8.gguf nano-q4.gguf > "nano-$mode.jsonl"
  python3 benches/score_transcribe.py "$nano/tests/samples.json" "nano-$mode.jsonl"
done
```

#### Original CUDA baseline

These earlier measurements precede the four-mode comparison above.

| Format | Timed passes (488.4 s audio each) | Mean time | Real-time multiple | CER, 14 languages | WER, 12 languages |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 15.40 s, 15.03 s | 15.21 s | 32.10× | 7.18% | 11.53% |
| Q4_K | 15.98 s, 15.78 s | 15.88 s | 30.76× | 7.30% | 11.39% |

Q8_0 delivered 4.4% higher throughput and was faster in 46 of 56 timed
pairs. The RTX 4080 processed the same clips 2.33× faster than the M3 Pro for
Q8_0 and 2.76× faster for Q4_K. All 112 timed transcripts matched the
corresponding Metal outputs exactly. The GGUF and audio checksums matched
across hosts.

## North schema projection

Use a matching North GGUF and tokenizer. By default this loads only the
tied embedding/head and final norm. Set `NORTH_FULL_MODEL=1` to load all
layers and time greedy generation with the same forced runs in both paths.

```sh
NORTH_GGUF=/path/to/North-Q4_K_M.gguf \
NORTH_TOKENIZER=/path/to/tokenizer.json NORTH_FULL_MODEL=1 \
cargo test --release --locked --features north-facet --lib \
  model::cohere::schema::tests::projection_benchmark -- --ignored --nocapture
```

For native Metal use `--no-default-features --features metal,north-facet`.
The test takes a fixed 2,048-element input and compares every selected logit
against its original vocabulary ID. It alternates dense and indexed calls,
discards four warmups and reports median wall time over 31 synchronized
calls per case. Readback includes materializing an FP32 vector on the CPU.
The input, packed weights and candidate ID tensors are already on device.
Full-model timing uses a one-token BOS prompt and seven paired runs of a
boolean, u32 and unit-enum object. The dense control gathers the same
candidate IDs on device after full projection. The eager pair bypasses graph
capture. With CUDA and `NORTH_FULL_MODEL=1` the same command additionally
runs both projections with batched prefill and CUDA graph decoding, plus
an indexed control replaying the prompt token by token. Run again with
`NORTH_FP8_PREFILL=1` on compatible CUDA hardware to enable North's FP8
dense and Q8 routed prefill paths.

### RTX 4090 results for North Q4_K_M

North Mini Code 1.0 has 262,144 vocabulary rows in its tied Q6_K head in
this checkpoint. The JSON plan took 102 ms to compile and upload (152
states). Reuse it across requests. Every checked FP32 score matched exactly
on the fixed benchmark input.

| Field | Candidates | Full head | Indexed | Speedup | Full with readback | Indexed with readback |
|---|---:|---:|---:|---:|---:|---:|
| Boolean | 8 | 504.8 µs | 45.3 µs | 11.14× | 589.9 µs | 56.4 µs |
| u32 | 1,000 | 497.7 µs | 39.0 µs | 12.78× | 580.5 µs | 52.8 µs |
| ASCII string | 173,709 | 500.3 µs | 354.4 µs | 1.41× | 584.4 µs | 415.1 µs |

The full-model comparison includes prompt prefill, generation and sampling.
It excludes model loading, tokenization, grammar compilation and output
validation. Rust tasks use rendered chat prompts and the same model instance
as the JSON task. The two paths produced identical token IDs on all runs.

| Output | Generated tokens | Full head | Indexed | Latency reduction |
|---|---:|---:|---:|---:|
| JSON decision | 19 | 109.17 ms | 100.31 ms | 8.1% |
| Rust minimum | 30 | 785.94 ms | 769.45 ms | 2.1% |
| Rust maximum | 30 | 782.50 ms | 771.62 ms | 1.4% |

These are short, fixed workloads. The Rust grammar fixes the signature
and branching structure. North chooses the operands, comparison and return
expressions. Both functions parsed with `syn` and passed five compile-time
assertions each. The timings do not establish a speedup for arbitrary Rust.

### North CUDA graph replay on RTX 4090 (before batched prefill)

Same North Q4_K_M checkpoint, release build and GPU. These four columns
come from one run. Each is median request latency in milliseconds over
seven paired samples, alternating the order of dense and indexed runs.
All requests start at position zero, including the entire prompt. The
eager path batches prefill and forced runs. The CUDA session replays
one transformer step per input token and a separate head graph at each
branching state. The last column compares the two indexed paths.

| Output | Prompt / reply tokens | Eager full | Eager indexed | Graph full | Graph indexed | Indexed latency reduction |
|---|---:|---:|---:|---:|---:|---:|
| JSON decision | 1 / 19 | 112.83 | 106.33 | 69.54 | 61.57 | 42.1% |
| Rust minimum | 152 / 30 | 778.41 | 769.90 | 606.09 | 593.84 | 22.9% |
| Rust maximum | 152 / 30 | 784.64 | 771.35 | 606.16 | 593.49 | 23.1% |

Within replay, selecting rows reduced latency by 11.5% for JSON and
about 2% for Rust. The 152-token Rust prompts pay transformer costs
without an output projection. All measured replies matched eager greedy
token IDs exactly. Both Rust functions passed the compile-time checks.

Warm timings exclude session construction, the first request and one
additional warmup pair. The test verifies that the projection graph count
stays fixed after the first request. Session setup includes transformer
warmup and capture. First request includes lazy head captures.

| Indexed session, in run order | Setup | First request | Head graphs |
|---|---:|---:|---:|
| JSON decision | 1,119.08 ms | 214.86 ms | 17 |
| Rust minimum | 105.79 ms | 602.28 ms | 26 |
| Rust maximum | 37.88 ms | 602.92 ms | 26 |

The first session pays for cold kernels. Later sessions benefit from
process-wide caches, so setup times depend on run order. Model loading,
tokenization and schema compilation are excluded from all request timings.

### Batched prompt prefill with CUDA graph decoding

North Mini Code Q4_K_M, RTX 4090. The Rust tasks ask for the smaller
or larger of two signed integers. Each uses a 152-token rendered prompt
and generates 30 tokens. The batched path prefills the first 151 tokens
directly into the graph's KV buffers. It replays the last prompt token
and decodes the reply with the same transformer and projection graphs.
The JSON control has a single prompt token and skips batching.

The command above runs three paths in rotating order with seven measured
samples after warmup. Values are median request latency in milliseconds.
No prompt prefix is reused. Session setup, initial graph capture, schema
compilation, tokenization and validation are outside the timed region.
The speedup compares indexed token replay with indexed batched prefill.
The full-head column uses the same batched prefill and projects all
262,144 rows before gathering valid scores.

With tensor cores off, the model uses up to 32 tokens per chunk. Batching
took 684.71 ms vs 595.00 ms for minimum and 686.12 ms vs 594.57 ms for
maximum. For this reason the default with tensor cores off remains token
replay. The benchmark explicitly requests batching for the comparison.

With `NORTH_FP8_PREFILL=1`, North uses FP8 dense and Q8 routed prefill
where supported. The entire prefix fits in one batch. This changes
prefill precision, while single-token decode retains its packed weights.

| Output | Token replay indexed | Batched full head | Batched indexed | Speedup |
|---|---:|---:|---:|---:|
| JSON decision | 61.72 | 69.67 | 61.71 | 1.00× |
| Rust minimum | 594.55 | 137.22 | 125.08 | 4.75× |
| Rust maximum | 593.72 | 137.32 | 125.22 | 4.74× |

All three paths matched eager greedy token IDs on these prompts. A separate
check switched from minimum to maximum on one session with 31-token chunks
and retried after a truncated reply. Both functions passed the compile-time
assertions. Other prompts may produce different tokens with reduced precision.

### Open Rust program generation

North Mini Code Q4_K_M on ryzen.local, RTX 4090. The default prompt asks
for a bitwise and arithmetic CLI. North generated [wordlab.rs](docs/wordlab/wordlab.rs)
with 177 lines, 5,564 bytes and 1,704 output tokens from 267 prompt tokens.
The limit was 4,096 tokens. All three warm generations matched the first
generation token for token. No first-choice candidate was rejected on this
prompt. The parser ran during decoding and accepted the completed file.
This measures full vocabulary projection with CPU grammar checks. It
does not measure a speedup from pruning vocabulary rows.

| Measurement | Time |
|---|---:|
| Prompt only, CUDA replay | 1,026.36 ms |
| Prompt only, FP8 batched prefill and last-token replay | 34.75 ms |
| First batched request | 15.32 s |
| Warm batched requests | 8.206, 8.329, 8.210 s |

The prompt-only medians over three synchronized trials show a 29.5×
speedup for prefill. The warm median including generation was **207.56
output tokens/s**. Model loading, grammar creation and session setup are
excluded. First request includes lazy projection capture and kernel warmup.

```sh
NORTH_GGUF=/path/to/North-Q4_K_M.gguf NORTH_TOKENIZER=/path/to/tokenizer.json \
NORTH_RUST_OUTPUT=generated.rs NORTH_RUNS=3 \
cargo test --release --locked --features north-rust --lib \
  long_rust_program -- --ignored --nocapture
```

Set `NORTH_RUST_PROMPT` to change the task. The output path must be new.
Earlier prompt variants hit the token limit or generated invalid tests.
This is a single successful generation benchmark, not a completion rate.

The unmodified executable passed 175 numeric row comparisons and
reported three invalid operands on stderr, though it returns success
on errors. Shift labels describe rotations. North supplied six tests
despite the request for eight. The original tests failed to compile.
The separate [patch](docs/wordlab/tests.patch) derives PartialEq, adds
integer suffixes and fixes two expected left rotations. All six then pass.
Run these checks on the reviewed sample from the repository root.

```sh
cd docs/wordlab
rustc --edition 2024 wordlab.rs -o wordlab
python3 check.py ./wordlab
patch -o corrected.rs wordlab.rs < tests.patch
rustc --edition 2024 --test corrected.rs -o wordlab-tests
./wordlab-tests
```

### Pest and CubeCL syntax DAG

Run the full `projection_benchmark` above with `NORTH_FULL_MODEL=1`
and `NORTH_FP8_PREFILL=1`. North Mini Code Q4_K_M on the RTX 4090 at
ryzen.local generated 30 tokens per 152-token Rust prompt. The Pest and
Facet grammars describe the same functions. All paths returned identical
greedy token IDs and both functions passed the Rust constant assertions.

| Median request, ms | Full projection | Indexed with host traversal | Pest GPU DAG |
|---|---:|---:|---:|
| Rust minimum | 138.34 | 128.11 | 123.94 |
| Rust maximum | 137.43 | 125.32 | 124.38 |

Each median uses seven warm requests with batched prefill and CUDA
graph decode. The DAG runs after the host controls, so small timing
differences may include run order effects. Setup and compilation are
excluded. The DAG uses a single projection graph with six rows per
step. Paths range from 30 to 73 tokens because the same source can
have different tokenizations. Both generations finished at the first
completion check. Replaying all 73 positions in an earlier trial took
about 265 ms. These results apply to the bounded grammar in
[choose.pest](src/model/cohere/schema/tests/choose.pest).

### Combined DAG replay and forced spans

The same FP8 benchmark now rotates four DAG variants. Split launches
the transformer and projection graphs separately. Combined captures
the transformer, row selection, projection, argmax and transition in
one graph. Skip adds a single GPU traversal of each forced chain and
uses transformer-only replay to fill its KV entries. Batch adds
tensor-core prefill for those entries. Timings include the prompt,
scheduler readbacks and output tokens. Setup, graph capture and one
warmup per variant are excluded. Each column is a median of seven runs.

The min/max prompts use the original Pest grammar. For a controlled
sweep, a separate token DAG puts a fixed Rust fragment between two
model choices. The 154-token input ends in `fn `. North chooses a
function name, follows the fixed fragment, then chooses between two
tokens. The full 51-token fragment ends at a comment. Shorter trials
use prefixes of that fragment to measure the cost of resuming decode.
These synthetic trials measure the effect of a known span, independent
of unconstrained program generation.

| Median request, ms | Split | Combined | Skip | Batch |
|---|---:|---:|---:|---:|
| Rust minimum | 123.97 | 123.88 | 124.62 | 124.53 |
| Rust maximum | 123.92 | 123.95 | 124.93 | 124.64 |
| 2 forced tokens | 38.95 | 38.96 | 39.03 | 43.42 |
| 4 forced tokens | 45.45 | 45.44 | 45.51 | 43.40 |
| 8 forced tokens | 58.49 | 58.48 | 58.50 | 44.86 |
| 16 forced tokens | 84.55 | 84.60 | 85.26 | 48.05 |
| 51 forced tokens | 200.33 | 199.18 | 204.52 | 50.90 |

All four variants matched token IDs on each input. The two-token row
explicitly overrides the production cutoff for the last column. Batching
first helped at four tokens among the tested lengths. At 51 it reduced
end-to-end latency by 74.6% (3.94× speedup over split replay). Combining
graphs alone made little difference. The extra history checks on short
runs cost about 0.6–0.7 ms on min/max compared with split replay.

### Nsight profile of North DAG decode

North Mini Code Q4_K_M, RTX 4090 on ryzen.local, FP8 prompt prefill.
The focused `profile_dag` test renders the same 152-token minimum prompt
as the DAG comparison. It loads the model once, warms the session and
checks every subsequent 30-token response against the first. In separate
untraced 15-request runs the median fell from **124.82 to 122.27 ms**
(2.0%). The before and after token IDs matched.

Nsight Systems 2025.5.2 traced CUDA graph nodes with one warmup and one
repeat per build. Both traces contained 35,600 graph kernel invocations.
Summed durations fell from 205.39 to 198.68 ms across both requests.
These sums exclude eager prompt prefill and host gaps. Kernel timings
under tracing should be compared separately from request latency.

| Kernel | Calls | Before, µs/launch | After, µs/launch | Registers/thread |
|---|---:|---:|---:|---:|
| Single-row RMS normalization | 3,000 | 6.98 | 5.33 | 184 → 48 |
| Top 8 of 128 experts | 2,880 | 3.67 | 3.34 | 33 → 39 |
| Routed Q4_K gate/up | 2,880 | 17.07 | 17.03 | 34 → 48 |

The separate seven-sample projection benchmark also passed token
parity and Rust compile-time checks. The production DAG medians were
121.76 ms for minimum, 121.90 ms for maximum and 50.63 ms for the
51-token forced span. The corresponding pre-tuning results above
were 124.53, 124.64 and 50.90 ms.

The original RMS kernel used one active warp for one row. The decode
specialization uses four warps, coalesces scalar loads and stores and
transposes the 128 partial sums in shared memory to preserve the FP32
reduction order. Nsight Compute recorded 2.36% achieved occupancy
before and 8.07% after on individual launches. Each launch contains
just one block, so occupancy remains low. The router now uses the unrolled top-eight path for
single-token CUDA inference as well as small batches.

Gate/up accounted for 23.9% of baseline graph kernel time. Nsight
Compute 2025.4.1 measured 78.04% of peak DRAM throughput and 88.80%
achieved occupancy on one baseline launch. Sharing activations between
gate and up in one warp increased mean time to 17.76 µs, so the two-warp
implementation remains. Using aligned 16-byte Q4_K header loads on
both warps measured 16.76 and 17.03 µs in separate traces. The small
difference from baseline is within run-to-run variation.

To reproduce, set `NORTH_GGUF` and `NORTH_TOKENIZER` as above. Use the
test executable printed by Cargo for `BIN`. The Nsight Compute command
requires GPU counter access. Run it from a directory where the profiler
can write its temporary files.

```sh
cargo test --release --locked --features north-rust --lib profile_dag -- --ignored --nocapture
NORTH_RUNS=1 nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --cuda-graph-trace=node --export=sqlite -o north-dag "$BIN" profile_dag --ignored --nocapture
NORTH_RUNS=1 ncu --clock-control none --kernel-name 'regex:^routed_gate_up_' \
  --launch-count 1 --kill yes --section SpeedOfLight --section LaunchStats \
  --section Occupancy "$BIN" profile_dag --ignored --nocapture
```

For graph-only timings, query the exported SQLite database.

```sql
SELECT s.value, k.gridX, k.blockX, k.registersPerThread, COUNT(*) AS calls,
       AVG(k.end-k.start)/1000.0 AS mean_us, SUM(k.end-k.start)/1e6 AS total_ms
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
WHERE k.graphNodeId > 0
GROUP BY k.shortName, k.gridX, k.gridY, k.blockX, k.blockY, k.registersPerThread
ORDER BY total_ms DESC;
```

### Expert weight loads and fused routing

On the same RTX 4090, North Mini Code Q4_K_M used a single warp to
compute sigmoid and select eight of 128 experts for one to eight tokens.
The kernel ranks the rounded probabilities to preserve saturated ties
and reconstructs winning weights from their keys. It avoids writing
and rereading a 128-element probability tensor per token per layer.

With the same `profile_dag` setup, the untraced 15-request median
fell from 122.27 to 120.70 ms (1.3%). The token IDs matched. Nsight
Systems traced 32,720 graph nodes versus 35,600 previously across
one warmup and one repeat. The 2,880 removed launches correspond
to 48 routed layers per token over 60 tokens. Summed graph kernel
time fell from 198.68 to 194.81 ms.

For aligned Q4_K expert down projections the single-token kernel now
reads the 16-byte header in one vector load. Nsight Compute measured
the following counters on one 2,048-block launch with 64 threads per
block. The counters include all inputs to that kernel.

| Q4_K routed down | Previous | Fused build |
|---|---:|---:|
| Global load instructions | 376,832 | 229,376 |
| L1/TEX global load sectors | 2,023,424 | 1,875,968 |
| L2 read sectors | 326,614 | 326,495 |
| DRAM bytes read | 7,111,808 | 7,111,936 |
| Mean graph node time across 1,440 launches | 9.90 µs | 9.71 µs |

The reduction of 147,456 instructions is three loads per Q4_K block
across eight experts, 2,048 rows and three blocks per row. L1/TEX
load sectors dropped 7.3%. DRAM bytes were essentially unchanged.
The baseline gate/up launch read 14,186,368 bytes from DRAM for
14,155,776 bytes of selected weights. The model still evaluates every
selected expert at the original precision.

To repeat the counter collection, use the Nsight Compute command above
with the Q4_K `routed_down` kernel name from the current Systems trace.
Replace the section options with the following metrics.

```sh
--metrics dram__bytes_read.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,lts__t_sectors_op_read.sum,gpu__time_duration.sum,smsp__sass_inst_executed_op_global_ld.sum
```

The separate seven-sample production DAG benchmark went from 121.76 to
120.28 ms for minimum and 121.90 to 120.63 ms for maximum. The 51-token
forced span went from 50.63 to 50.85 ms. All variants matched the
reference IDs. In the open Rust benchmark the median of three warm
requests was 7.975 s (213.68 output tokens/s). The generated 1,704
tokens reproduced the original 177-line wordlab file byte for byte.
The earlier open Rust measurement predates multiple kernel changes,
so it does not isolate the effect of this fusion.

### Speculative syntax DAGs and shared expert weights

North Mini Code Q4_K_M on the RTX 4090 at `ryzen.local`, FP8 prefill,
CUDA graph replay and a 152-token prompt. Each cell is the median of
15 untraced warm requests in milliseconds, including prompt processing
and transferring the answer. The two functions use the same six-choice
Pest DAG. All verifier widths reproduced the serial 30-token sequences
exactly, including after a deliberately truncated request.

| Positions per replay | Minimum | Maximum | Verifier calls, min / max |
|---|---:|---:|---:|
| 1 | 120.58 | 120.59 | serial |
| 2 | 88.10 | 92.10 | 14 / 15 |
| 4 | 78.40 | 84.13 | 8 / 9 |
| 8 | 74.61 | 83.73 | 5 / 6 |
| 8, gate/up sharing disabled | 78.07 | 87.90 | 5 / 6 |

Width eight sped up the complete requests by 1.62× and 1.44×.
Matching expert pairs accounted for a 4.4% and 4.7% latency reduction
against the same width with sharing disabled. An instrumented minimum
request found 5,871 disjoint pairs among 15,360 top-eight selections
across 48 routed layers and five batches, including rejected positions.
That permits 38.2% fewer gate/up weight streams for those routes.
Actual DRAM traffic depends on caching.

Nsight Systems traced a warmup and one repeat of minimum. Width eight
used 6,552 graph nodes and 100.16 ms of summed graph kernel time,
compared with 32,720 and 194.81 ms in the preceding serial trace.
Both width-eight runs launched 480 routed gate/up kernels. Pairing
lowered their mean from 79.36 to 67.13 µs and their total from 38.09
to 32.22 ms. Routed down projections still consumed 27.27 ms.

With `compile_pest_literals`, single-position replay took 66.36 ms
and 66.33 ms. The two 35-token functions parsed and used `<=` and
`>=` respectively. This option changes tokenization and can change
the generated source. A separate 277-token Rust function with two
choices around a fixed body produced identical IDs and parsed at all
four chunk limits. The limit applies to the prompt and fixed body
together, so these times include the effects of both.

| Requested chunk cap | 32 | 64 | 128 | 512 |
|---|---:|---:|---:|---:|
| Median request (ms) | 286.75 | 166.21 | 113.94 | 60.75 |

In the 512-cap Systems trace, the three busiest matmul kernels
accounted for 68.75 ms across the warmup and repeat, measured from
the first graph node onward. Single-position routed gate/up took
3.23 ms across 192 launches. The combined width-eight verifier and
512-cap run also reproduced the 277 reference IDs.

These workloads have predictable continuations. Open-ended Rust uses
a separate parser and does not receive these speedups. To reproduce,
use the model and tokenizer paths from the focused benchmark above.

```sh
NORTH_SWEEP=1 NORTH_RUNS=15 "$BIN" profile_dag --ignored --nocapture
BURN_GGUF_CUDA_EXPERT_REUSE=0 NORTH_SWEEP=1 NORTH_RUNS=15 "$BIN" profile_dag --ignored --nocapture
NORTH_ROUTE_STATS=1 NORTH_VERIFY_WIDTH=8 NORTH_RUNS=1 "$BIN" profile_dag --ignored --nocapture
```

For the Systems command above, set `NORTH_VERIFY_WIDTH=8` or
`NORTH_LONG_CHUNK=512` and `NORTH_RUNS=1`. Leave route instrumentation
off during profiling and latency measurement.

### DSpark verification for open Rust

The Wordlab task above ran again on `ryzen.local` with North Q4_K_M,
FP8 prompt prefill, the companion DSpark GGUF and an RTX 4090. Each
timing includes prompt processing and Rust prefix checks and excludes
weight loading and session construction. Medians use three untraced
requests after a first request for graph capture and kernel warmup.

| Mode | Warm median | Output tokens/s | Target replays |
|---|---:|---:|---:|
| Original serial Rust session | 7.970 s | 213.79 | 1,705 |
| Single position with DSpark context updates, no proposals | 8.461 s | 201.39 | 1,705 |
| DSpark, width four | 5.557 s | 306.63 | 592 |
| DSpark, adaptive | 5.129 s | 332.21 | 524 |
| DSpark, adaptive with early Rust checks | 5.159 s | 330.31 | 524 |

All modes reproduced the original 1,704-token, 5,564-byte file byte
for byte. No target winner needed a grammar correction on this prompt.
The opt-in early checks shortened eight of 443 drafts, including any
potential stops. Only one width-four launch changed to width two,
reducing target positions from 2,129 to 2,127. The extra prefix work
showed no speedup here. The parser fallback and discarded suffixes
are also covered by unit tests. The generated program retains the
test errors described in the Wordlab section.

The adaptive verifier ran 443 draft blocks and accepted 1,261 of the
1,627 proposals actually compared (77.5%). It launched 35, 105, 297
and 87 verifications at widths one, two, four and eight respectively.
The first request took 16.30 s versus 15.05 s for the original session.
A separate adaptive run had a warm median of 5.106 s (333.70 tokens/s).
The single-position control still projects the draft context from
target hidden states. Its GPU winner readback alone did not offset
that extra work.

Nsight Systems recorded one adaptive generation with 390,516 graph
kernel launches totaling 4.366 s of kernel time. Routed gate/up and
down accounted for 1.017 s and 0.785 s respectively (41.3% combined).
The 524 large vocabulary matvec launches took 0.282 s. All positions
still use the full vocabulary. These are summed kernel durations
from a separate trace, excluding operations outside graphs.

To reproduce with the benchmark binary and weights above, set
`NORTH_DSPARK` to the companion GGUF path. Use distinct new output
paths to compare generated bytes with `cmp`.

```sh
export NORTH_DSPARK=/path/to/dspark.gguf NORTH_RUNS=3
"$BIN" long_rust_program --ignored --nocapture
NORTH_VERIFY_WIDTH=1 "$BIN" long_rust_program --ignored --nocapture
NORTH_VERIFY_WIDTH=4 "$BIN" long_rust_program --ignored --nocapture
NORTH_SCREEN=1 "$BIN" long_rust_program --ignored --nocapture
NORTH_RUNS=0 nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --cuda-graph-trace=node --export=sqlite -o open-rust "$BIN" long_rust_program --ignored --nocapture
```

### Semantic DAG specialization and replay

On `ryzen.local`, the [semantic benchmark](src/model/cohere/schema/semantic/tests.rs)
uses the RTX 4090, North Mini Code Q4_K_M and FP8 prefill. A 16-token prompt
drives a finite 109-token Rust function. The graph chooses a local variable
name, then a boolean condition and twelve integer references. Each reference
starts with 26 single-letter possibilities. Lookup against a four-parameter
external catalog and the current lexical scope leaves two boolean names or
three integer names. The choice of local declaration changes which third
integer name is visible.

The CPU examined 191 distinct states and 841 edges from a 110-node template.
The filtered graph had 186 nodes after suffix sharing. Binding took 117.6 µs
median over 101 builds, excluding device upload. Reuse this graph across
prompts with the same semantic environment.

| Generation path | Median request | Observed range |
|---|---:|---:|
| Full vocabulary projection then gather legal rows | 351.79 ms | 345.99–352.59 ms |
| Indexed projection, same host sampler | 345.20 ms | 339.39–345.82 ms |
| Combined greedy CUDA DAG replay | 199.37 ms | 197.40–206.10 ms |

The modes rotated order for 15 warm requests each after one warmup. Times
include prompt processing and exclude session setup and capture. Every run
matched the full-projection reference token for token. All three modes use
the same semantic constraints. Indexed projection saved 1.9% in the host
sampler. The 1.76× overall speedup includes combined replay and batching
of deterministic runs. It does not isolate the effect of semantic pruning.
No draft model was used. The output passed `syn` and a separate Rust 2024
metadata compilation. The two generated branches were identical and the
standalone function and parameter `d` were unused.

The separate CPU benchmark enumerated a closed catalog with one matching
type per eight symbols. Each synthetic spelling used one ID per ASCII byte.
Build time is a single measurement for enumeration, prefix sharing and graph
validation. Binding is the median of 21 runs, excluding result traversal.

| Names | Surviving names | Build | Bind |
|---:|---:|---:|---:|
| 64 | 8 | 54.6 µs | 29.2 µs |
| 1,024 | 128 | 417.6 µs | 387.3 µs |
| 8,192 | 1,024 | 2.78 ms | 3.29 ms |

```sh
NORTH_GGUF=/path/to/North-Q4_K_M.gguf NORTH_TOKENIZER=/path/to/tokenizer.json \
cargo test --release --locked --features north-rust --lib schema::semantic::tests \
  -- --ignored --test-threads=1 --nocapture
```

### Incremental Rust semantic checks on CUDA

Wordlab on `ryzen.local`, RTX 4090, North Q4_K_M, FP8 prompt prefill and
adaptive DSpark verification. Each row is a separate process with one
warmup and three untraced warm requests. Times include the prompt, CPU
parsing, semantic transactions and token readback. The order was syntax
only, CPU, then CUDA.

| Mode | Warm range (s) | Median (s) | Tokens/s |
|---|---:|---:|---:|
| Syntax only | 5.078–5.116 | 5.082 | 335.30 |
| CPU semantic stack | 5.091–5.124 | 5.102 | 333.98 |
| CUDA semantic stack | 5.082–5.119 | 5.089 | 334.86 |

The CUDA median was 0.13% slower than syntax only. The ranges overlap.
These samples establish no throughput advantage. All runs generated
1,704 tokens with 443 draft blocks and 524 verifier replays. All three
files matched the original Wordlab source byte for byte, including its
known test issues. Both semantic modes ran 57 transactions including
19 resolve, member, argument, call-end or type-check instructions.
No winner was rejected here. Separate CPU and CUDA fixtures force
rejections, retry lower-ranked candidates and check scope rollback.

In a separate Nsight Systems trace, the 57 `semantic_step` launches used
one 128-thread block each and took 496.6 µs in total, averaging 8.71 µs
with a maximum of 10.18 µs. That duration excludes encoding, queueing
and host synchronization. The device returns one 32-bit verdict per
transaction. The stack kernels run outside the captured model graphs.
Routed gate/up and down still took 1.015 s and 0.788 s of summed graph
kernel time respectively.

Using the same binary, GGUF, tokenizer and DSpark environment as the
open Rust benchmark, leave draft screening and fixed width unset.

```sh
unset NORTH_VERIFY_WIDTH NORTH_SCREEN NORTH_SEMANTICS NORTH_RUST_OUTPUT
export NORTH_RUNS=3
"$BIN" long_rust_program --ignored --nocapture
NORTH_SEMANTICS=cpu "$BIN" long_rust_program --ignored --nocapture
NORTH_SEMANTICS=cuda "$BIN" long_rust_program --ignored --nocapture
NORTH_SEMANTICS=cuda NORTH_RUNS=0 nsys profile --trace=cuda --sample=none \
  --cpuctxsw=none --cuda-graph-trace=node --export=sqlite -o rust-stack \
  "$BIN" long_rust_program --ignored --nocapture
"$BIN" device_stack_parity rust_gpu_checks gpu_semantic_retry --ignored --test-threads=1
```

### Typed crate constants before projection on ryzen.local

North Mini Code Q4_K_M on RTX 4090, FP8 prefill, CUDA semantics, adaptive
DSpark and CUDA graph replay. The prompt in
`src/model/cohere/schema/graph/rust/constants.txt` asks for a verbatim copy
with four swapped bool/u32 references. The supplied catalog contains four
constants. With only the previous incremental checks, the model copied all
four errors (rustc E0308, 875.22 ms median over five warm runs).

Both controls below use the same reference boundaries and type policy.
After one warmup per mode, 15 alternating pairs generated the same 100 token
IDs from 252 prompt tokens. Scalar indexed decoding also matched. The
corrected file passed `rustc --edition=2024 --emit metadata`.

| Target projection | Rows at 14 closed positions | Median including prefill | Output tok/s |
| --- | ---: | ---: | ---: |
| Full vocabulary then filter | 3,670,016 | 885.88 ms | 112.88 |
| Indexed legal rows | 61 | 880.71 ms | 113.54 |

Of 91 spelling-compatible candidate rows, type checks excluded 30. In the
dense control two top catalog tokens (`PORT` and `ENABLED`) lost on type.
After those corrections the model chose compatible names itself. These
counts exclude the draft head and ordinary target positions.

The indexed path won 10 of 15 pairs. The 0.58% difference between medians
is small relative to run variation. A separate synthetic hidden vector at
a bool slot after `crate::` took 539.04 µs dense vs 82.85 µs indexed (eight
rows), medians of 31 trials after four warmups including ID transfer,
scoring, readback and selection. The 6.5× head speedup applies to that
slot. Pausing speculation increased target replays from 26 to 35 compared
with the invalid output, so no overall speedup over that run was observed.

With NORTH_GGUF, NORTH_TOKENIZER and NORTH_DSPARK exported to the model,
tokenizer and draft paths, reproduce with the following commands.

```sh
NORTH_RUNS=15 cargo test --release --locked --features north-rust --lib constant_projection -- --ignored --nocapture
NORTH_SEMANTICS=cuda NORTH_RUNS=5 NORTH_RUST_PROMPT="$(cat src/model/cohere/schema/graph/rust/constants.txt)" \
  cargo test --release --locked --features north-rust --lib long_rust_program -- --ignored --nocapture
```

### Batched verification across typed Rust references

The same `constant_projection` command now rotates three modes in each
round. On ryzen.local (RTX 4090, North Q4_K_M, FP8 prefill, adaptive
DSpark, CUDA semantics), one warmup per mode preceded 15 measured rounds.
All modes emitted the same 100 tokens from the 252-token adversarial
prompt. The dense control rejected PORT and ENABLED on type. The generated
file passed Rust 2024 metadata compilation.

| Mode | Median incl. prefill | tok/s | Target replays | Typed positions | Typed vocabulary rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 · scalar dense then filter | 914.39 ms | 109.36 | 35 | 14 | 3,670,016 |
| 1 · scalar indexed | 914.08 ms | 109.40 | 35 | 14 | 61 |
| 2 · batched indexed | 894.01 ms | 111.86 | 28 | 16 | 67 |

Batched verification lowered median latency 2.19% relative to scalar
indexed verification and won all 15 comparisons. Counts include typed
positions scored speculatively, even if the decoder discarded them.
Four verifier calls combined open and typed positions. Five contained
multiple typed positions. Calls can belong to both groups. Verification
widths 1/2/4/8 ran 4/6/12/6 times, compared with 16/1/12/6 in scalar mode.

A separate Nsight Systems trace measured one warm generation per mode.
With the same model environment, set BIN to the release library test binary.

```sh
TMPDIR="$PWD" NORTH_RUNS=1 nsys profile --trace=cuda --sample=none \
  --cpuctxsw=none --cuda-graph-trace=node --export=sqlite -o refsBatch \
  "$BIN" constant_projection --ignored --nocapture
```

Filter CUDA activities by the logged round 1 epoch and duration, subtracting
`TARGET_INFO_SESSION_START_TIME.utcEpochNs` from the epoch for trace time.
Scalar indexed to batched indexed gave 24,288 to 21,851 kernel invocations
and 267.42 to 251.43 ms summed kernel duration. Routed gate/up and down
kernels together fell from 102.45 to 97.27 ms. Draft graph launches grew
from 17 to 24, leaving total graph launches at 52. Gaps longer than 1 ms
between kernels summed to 642 ms in the batched trace. Investigate host
work and synchronization before attributing those gaps to specific code.
These trace times are separate from the unprofiled medians.

### Pruning external constants through Rust imports on ryzen.local

The `external_projection` test uses North Mini Code Q4_K_M, RTX 4090, FP8
prefill, DSpark, CUDA semantics and graph replay. The 277-token prompt in
`src/model/cohere/schema/graph/rust/external.txt` asks for a verbatim copy
of six wrong-type initializers. Rustdoc supplied 14 primitive constants
from `std::f32` and 2,915 from `object::elf`. Cargo renamed object to binary.
The generator emitted `use std::f32 as floats;` and `use binary::elf as elf;`.
The test opts into those entire indexed constant sets.

With semantic checks and projection constraints disabled, North copied
all six errors (114 tokens, six E0308 diagnostics). The scalar dense
control scored all vocabulary logits, ranked spelling-compatible tokens
and applied the type filter. Four top token pieces on the corrected path
failed the type check, MAX and ANT in floats, PT and HT in elf. This count
differs from the number of invalid lines in the original program because
each correction changes the following context. All three constrained
modes matched on 121 tokens. Rust 2024 metadata compilation passed with
three warnings about deprecated std::f32 module constants. Compatible
types do not guarantee intent. For instance, the model chose SHN_LORESERVE
for a u16 variable called kind.

One warmup per mode preceded 15 rounds with rotated order. Times include
prefill and generation. Model load, rustdoc indexing, graph setup, parsing
the final file and compiler checks are outside the warm measurements.

| Mode | Median | Output tok/s | Target replays | Typed positions | Typed rows scored |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 · scalar dense reference | 1,013.86 ms | 119.35 | 51 | 27 | 7,077,888 |
| 1 · batched dense then gather | 1,001.53 ms | 120.81 | 41 | 28 | 7,340,032 |
| 2 · batched indexed | 989.65 ms | 122.26 | 41 | 28 | 263 |

The two batched modes used identical widths, prefix plans and dense scoring
for open positions. Mode 1 projected the full vocabulary at typed positions
and gathered the legal logits. Mode 2 scored only legal rows. Both excluded
168 spelling-compatible candidates on type. Eleven calls mixed open and
typed rows, and three contained multiple typed positions. Counts include
speculative work that did not commit. Indexed scoring won 14 of 15 rounds,
with a 1.19% difference between medians. Its slowest sample took 1,130.68 ms.
A separate single synthetic hidden vector at `let kind: u16 = elf::` took
540.40 µs dense and 83.28 µs indexed (13 rows), medians of 31 warm trials.

A separate Nsight Systems node trace used one warm generation per mode
and the epoch windows described above. Batched dense and indexed each
launched 77 graphs. Summed kernel time went from 341.26 to 328.98 ms,
with 31,790 and 31,743 kernel invocations. Outside graphs, kernels named
matvec or routed_matmul totaled 19.08 and 6.34 ms respectively. Routed
gate/up and down kernels together stayed near 121.9 ms in both runs.
The indexed trace had 682 ms of inter-kernel gaps over 1 ms. The trace
does not establish their cause.

To reproduce, create a separate library package named `alias-example`
with an empty `src/lib.rs` and this Cargo.toml.

```toml
[package]
name = "alias-example"
version = "0.1.0"
edition = "2024"

[dependencies]
binary = { package = "object", version = "=0.37.3", default-features = false, features = ["elf", "read_core"] }
```

Inside the fixture, with rust-docs installed, prepare the dependency and
export its paths. Use the same shell for the model run.

```sh
export NORTH_SYSROOT="$(rustc --print sysroot)"
export NORTH_METADATA="$PWD/metadata.json"
cargo metadata --format-version 1 > "$NORTH_METADATA"
cargo doc --locked --lib
cargo build --locked --lib
```

Back in burn-gguf, set NORTH_GGUF, NORTH_TOKENIZER and NORTH_DSPARK
as above. Set BIN to the release library test executable printed by Cargo.

```sh
NORTH_RUNS=15 cargo test --release --locked --features north-rust --lib external_projection -- --ignored --nocapture
TMPDIR="$PWD" NORTH_RUNS=1 nsys profile --trace=cuda --sample=none \
  --cpuctxsw=none --cuda-graph-trace=node --export=sqlite -o aliasProfile \
  "$BIN" external_projection --ignored --nocapture
NORTH_RUNS=0 NORTH_RUST_PROMPT="$(cat src/model/cohere/schema/graph/rust/external.txt)" \
  NORTH_RUST_OUTPUT=unfiltered.rs "$BIN" long_rust_program --ignored --nocapture
```

For compiler verification, check the printed SOURCE block and unfiltered
source separately as `src/main.rs` in the fixture with `cargo check --locked`.
The measurements here used equivalent metadata-only rustc checks linked
against the fixture's object rlib as binary.

### Bounding Burn Fusion work during prompt prefill

Reused the external constants workload, machine, model and commands above
in a fresh process. The baseline is commit a8b38fb. Each median covers 15
warm requests. Throughput in both tables uses the measured 121 output tokens
divided by total request time, correcting the earlier baseline rates that
used 100 tokens. The original latency measurements are unchanged.

| Mode | Previous median | New median | New output tok/s | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Scalar dense | 1,013.86 ms | 362.32 ms | 333.96 | 2.80× |
| Batched dense | 1,001.53 ms | 349.63 ms | 346.08 | 2.86× |
| Batched indexed | 989.65 ms | 337.62 ms | 358.39 | 2.93× |

Indexed samples ranged from 332.66 to 477.69 ms. The generated file
matched the baseline byte for byte, with the same four wrong-type winners
in the scalar control. All three modes and fixed verification widths 2
and 8 matched the serial token IDs. The indexed verifier still used 41
target replays and scored 263 rows across 28 typed positions.

The original trace placed 59 of the 60 inter-kernel gaps longer than
1 ms before the first decode graph. In a separate CPU sample the hottest
leaf functions during that interval were Burn Fusion execution policy,
Burn IR operation comparisons and Fusion tensor conversion. The fix
submits pending operations after each layer during eager prompt prefill,
limiting the queue the fusion planner must compare. No new device
synchronization or prompt caching is involved.

Nsight Systems results for the indexed path use one warm request in
each separate CUDA node trace. The first graph kernel marks the end of
the eager prefill interval. Gaps are positive differences between the
start of a kernel and the preceding kernel's end in start-time order,
within the logged request window.

| Indexed request in Nsight | Before | After |
| --- | ---: | ---: |
| Time before first graph kernel | 720.9 ms | 37.0 ms |
| First graph kernel through request end | 331.4 ms | 329.1 ms |
| Gaps over 1 ms | 60 totaling 682.24 ms | 0 |
| All positive inter-kernel gaps | 721.69 ms | 35.30 ms |
| Largest gap | 24.20 ms | 0.98 ms |
| Summed kernel durations | 328.98 ms | 330.13 ms |
| CUDA graph launches | 77 | 77 |

For host attribution use a separate run with CPU sampling enabled.
Compare samples in the prefill window using COMPOSITE_EVENTS.start,
SAMPLING_CALLCHAINS.id and the symbol names in StringIds. The times in
the table above come from the CUDA-only profiling command.

```sh
TMPDIR="$PWD" NORTH_RUNS=1 nsys profile --trace=cuda,osrt \
  --sample=process-tree --cpuctxsw=process-tree --backtrace=dwarf \
  --cuda-graph-trace=node --export=sqlite -o prefillHost \
  "$BIN" external_projection --ignored --nocapture
```

In the separate CPU traces, the indexed prefill window contained 699 leaf
samples before and 41 after. Burn Fusion execution policy accounted for
160 of the original leaf samples and none in the shorter post-change
window. These are sample counts, not exact function timings.

### Generating a section inventory CLI

This workload asks North to write a Rust 2024 program from a specification.
It reads text records, groups them by ELF section type using a BTreeMap,
checks u64 totals for overflow, and reports errors with physical line
numbers. The prompt requests eight tests. The benchmark uses the same
Cargo alias fixture, model paths and rustdoc environment as
`external_projection`. It indexes `binary::elf` and enables typed constant
projection. Use a new output path for each run.

```sh
NORTH_RUST_SECTIONS=1 NORTH_SEMANTICS=cuda NORTH_RUNS=3 \
  NORTH_RUST_OUTPUT=sections.rs "$BIN" long_rust_program --ignored --nocapture
```

The default prompt in `src/model/cohere/schema/graph/rust/sections.txt`
includes feedback from the first attempt. To repeat the first attempt,
set `NORTH_RUST_PROMPT` to the portion before “Compiler feedback” with
trailing whitespace removed. The benchmark parses generated source and
checks token parity. Review generated code before compiling or executing
it separately.

On ryzen.local, the initial 470-token prompt yielded 184 lines and 1,322
output tokens. Median request time was 3.669 s (360.29 tok/s) after
warmup. The output parsed, but used `object::elf` despite the Cargo rename,
omitted main and compared String with &String in a test. The unknown path
remained open and no projection subsets activated. The retry supplied the
correct imports, three constant declarations, their documented numeric
values and compiler feedback.

The 679-token retry generated 189 lines and 1,306 tokens in 3.565 s
(366.31 tok/s). It used the intended aliases. The head scored 384 rows
at 22 typed positions. Rust rejected a Copy derive on a struct containing
String (E0204). After removing that derive in a diagnostic copy only,
six of eight generated tests passed. The failures involved comment
handling and an extra newline in the expected output.

For a third generation, append a blank line and the following feedback
to the default prompt via `NORTH_RUST_PROMPT`.

```text
Additional feedback: do not derive Copy on Section (E0204 because String is not Copy). Use #[derive(Debug)] only. In report, continue early for trimmed empty and # lines BEFORE calling parse_line. Include the physical line number in EVERY overflow error. Use single-line Rust strings containing explicit backslash-n escapes in tests, never multiline strings. Check your test arithmetic, for example "# hi\none PROGBITS 100\n\ntwo NOBITS 200\n" must produce "1 1 100\n8 1 200\nTOTAL 2 300\n".
```

This attempt exhausted the 4,096-token limit. A fourth attempt with a
shorter specification generated a 160-line CLI (1,245 tokens, 3.299 s,
377.35 tok/s). The executable built but printed count before code. It
passed 1/103 valid and 12/12 invalid independent cases. The generated
unit tests failed to compile with E0277.

The fifth prompt specified the exact formatting loop and requested
literal expected strings in tests. To reproduce it, set
`NORTH_RUST_PROMPT="$(cat src/model/cohere/schema/graph/rust/sections-guided.txt)"`
alongside the sections benchmark settings.

The fifth attempt generated 131 lines and 1,116 tokens from 629 prompt
tokens. Three warm runs matched the initial token IDs. Median latency was
2.988 s (373.48 tok/s), including prefill. DSpark accepted 839 of 1,064
compared proposals. The semantic stack processed 82 batches and 38 checks.
At 22 projected positions the head scored 384 rows and excluded 115
spelling-compatible rows by type. The decoder recorded no post-selection
rejections. Pruned logits are unobserved, so these exclusions do not
establish that a wrong-type token would have won.

The unedited CLI passed 103 valid and 12 invalid independent cases. The
valid set included 100 seeded random inventories compared against a Python
reference, repeated names, comment and blank lines, CRLF, zero bytes and
u64::MAX. Invalid cases checked nonzero exit, empty stdout and the physical
line number on stderr, including both group and cross-group overflow.
Seven of eight model-written tests passed. For inputs of 5 and 7 bytes
of type PROGBITS the grouping test expected one record totaling 5. Changing
only its expected row to `1 2 12` made all eight pass. This was a guided
retry with an explicit formatting example.

### Compiler-guided speculation on the original sections task

Use the same CUDA, DSpark and rustdoc environment as above. Build the
alias fixture with the rustc on PATH and select its object rlib. Run in
isolation because this benchmark invokes rustc on model output.

```sh
cargo build --manifest-path alias-fixture/Cargo.toml --target-dir alias-fixture/target
export NORTH_OBJECT=$(ls alias-fixture/target/debug/deps/libobject-*.rlib)
NORTH_RUNS=3 NORTH_RUST_OUTPUT=checked.rs "$BIN" checked_sections --ignored --nocapture
```

The first pass uses the original 470-token task, without the later
compiler feedback, sample rows or ELF values. Each pass can generate
4,096 tokens within an 8,192-token context. The retry budget is three.
Times include prompt rendering and prefill, speculative generation,
diagnostic handling, and binary and test metadata checks on every pass.
They exclude initial model loading and subsequent execution of the CLI
and its tests.

On ryzen.local the warmup took 28.018 s. Three warm runs took 4.479,
4.454 and 4.600 s (median 4.479 s). All four produced identical
203-line, 5,630-byte files after one retry.

| Pass | Prompt tokens | Output tokens | Accepted / compared | Warm median |
| --- | ---: | ---: | ---: | ---: |
| Original task | 470 | 1,322 | 962 / 1,277 | 3.813 s |
| Missing main | 1,928 | 117 | 79 / 113 | 0.658 s |

The first pass reproduced the three unresolved object paths (E0433),
missing main (E0601) and String versus &String assertion (E0277).
The compiler-guided edits replaced the three paths with the supplied
binary alias and added `.as_str()` to the assertion operand. DSpark
generated only main on the retry. Both metadata checks passed.

After source review the unedited CLI passed 103 valid and 12 invalid
independent cases from the inventory harness above. Five of eight
model-written tests passed. The comments and blank lines, maximum u64,
and sorting and grouping tests expected incorrect numeric ELF section
codes. Compilation does not validate expected output.

### First-pass Rust quality on ryzen.local

Use the same model, DSpark weights, tokenizer, CUDA, Cargo alias fixture,
rustdoc environment and NORTH_OBJECT as for checked_sections. The Linux
runner requires Python 3, bwrap, prlimit and GCC. Use a new output directory.
The executable is the release lib test binary built with north-rust.

```sh
RUNNER=src/model/cohere/schema/graph/rust/quality/evaluate.py
NORTH_QUALITY_DIR=quality "$BIN" rust_quality --ignored --nocapture
python3 "$RUNNER" score quality/*.rs
```

Each pair shares the exact tokenized input, Rust fence, greedy DSpark
graphs, FP8 prefill and 4,096-token budget. The plain control bypasses
Rust parsing, semantic checks and projection subsets while retaining the
same byte decoder and stop rules. The constrained arm uses syntax, CUDA
semantics and a typed index of binary::elf. Neither arm gets retries.
Count missing files as failures. Score the library cases from an external
Rust consumer and the inventory case via stdin/stdout. Model-written
unit tests are a separate metric. The benchmark checks one deterministic
sample per prompt.

| Task | Unconstrained | Constrained |
| --- | --- | --- |
| Original inventory CLI | Unresolved object crate, missing main | Same |
| Merge intervals | Token limit | Same |
| Decimal parser | Borrow of moved iterator | Same |
| Unicode runs | 1/5 independent, 1/6 generated | Same |
| Sum with cancellation | 4/6 independent, 5/5 generated | Same |
| ELF kind lookup | Unresolved object crate | Same |
| Additional ELF header repair | Type errors | 1/1 independent, 3/3 generated |

On the first six tasks, both modes parsed five files, compiled two,
and passed all independent checks on zero tasks. The five completed
pairs were byte-identical. Neither model output used a recognized typed
constant path. The runs implementation skipped the first character in
its counts. The sum implementation rejected intermediate overflow even
when the final result fit i64.

The additional header repair challenge deliberately puts three constants
in the wrong typed positions. Run it alone with NORTH_QUALITY_CASE=header.
Constrained decoding used 13 subset positions and scored 245 rows.
It selected EM_X86_64, PT_LOAD and ELFCLASS64 for u16, u32 and u8
respectively, and the external consumer observed (62, 1, 2). The plain
arm retained the swapped constants. This targeted case demonstrates a
benefit when type filtering applies. It provides little evidence about
the average improvement across arbitrary tasks.

### Test-guided inventory retries on ryzen.local

```sh
NORTH_RUNS=3 NORTH_RUST_OUTPUT=compiler_sections.rs \
  "$BIN" checked_sections --ignored --nocapture
NORTH_RUNS=3 NORTH_TEST_GUIDE=1 NORTH_RUST_OUTPUT=tested_sections.rs \
  "$BIN" checked_sections --ignored --nocapture
python3 "$RUNNER" score compiler_sections.rs tested_sections.rs
```

The initial 470-token prompt is unchanged. After compiler repair, the
test-guided arm runs the generated tests and retrieves the documented
integer literals from the object dependency under the binary alias.
The 493-token repair prompt contains the failing test names, inputs,
counts, sums and rustdoc values. DSpark emits 60 tokens assigning numeric
codes to groups. The policy validates membership and uniqueness, sorts
the rows and preserves all counts, sums, formatting placeholders and
TOTAL rows. Only three expected literals change. The model receives
neither actual program output nor the independent test cases.

| Retry policy | Warm times (s) | Median | Generated tests | Independent CLI |
| --- | --- | ---: | ---: | ---: |
| Compiler | 4.470, 4.452, 4.606 | 4.470 s | 5/8 | 115/115 |
| Compiler and tests | 5.176, 5.176, 5.300 | 5.176 s | 8/8 | 115/115 |

Each policy generated identical files across warmup and three warm runs.
The extra 0.706 s (15.8%) includes building and running tests before
and after correction. The last decode and verification pass took a
median 0.478 s with 50/54 draft tokens accepted. Independent evaluation
is outside the timer. The CLI implementation is unchanged. Both files
use fully qualified paths and module-level constants, missing the
prompt's requested elf import and parser-local constants. This policy
addresses incorrect test fixtures for this inventory format. A guide
for implementation bugs should freeze tests and permit program edits.

### Blind API generation on ryzen.local

Use the Linux prerequisites for the quality runner, offline Cargo, rustdoc
and the same North model, DSpark, tokenizer and NORTH_SYSROOT. Choose a
fresh output directory. Each prepare creates three new local Cargo
dependencies, their rustdoc HTML, metadata, and separately held answer
keys. The benchmark only reads the metadata and declaration index during
generation. No generated source, compiler feedback or test results enter
subsequent prompts.

```sh
RUNNER=src/model/cohere/schema/graph/rust/quality/novel.py
export NORTH_NOVEL_DIR="$PWD/blind"
python3 "$RUNNER" prepare
"$BIN" unseen_api --ignored --nocapture
NORTH_NOVEL_LOCALS=1 "$BIN" unseen_api --ignored --nocapture
python3 "$RUNNER" score
```

Repeat with a new directory and NORTH_NOVEL_NAMES=letters to replace
16 random hex characters with 14 random lowercase letters after the
common f_ prefix. Five symbols per library have no documentation in the
prompt. The model gets the crate alias, required wrapper signature and
task. The three-call prompts give the type sequence u32 → u16 → u64 → u8.
The typed version explicitly requests three annotated let bindings.
The open version leaves the expression form to the model. The last two
tasks ask for wrapping double and triple, opaque functions sharing a
u32 → u32 signature.

The unconstrained control is generated once per prompt per batch and
scored against all three dependencies because it has no dependency
information. Each constrained sample sees a fresh grammar for its
dependency. The 512-token budget, greedy decoding and inputs are held
constant. Each completed source is compiled as a library. A separate
consumer compares the result with direct calls on seven edge inputs and
256 generated inputs. The score counts a wrapper only if all 263 match.

Results across six libraries, three per naming scheme, on ryzen.local.
Each entry counts wrappers passing every input. No retries were enabled.

| Prompt | Unconstrained | Function names by result type | Also restrict local arguments |
| --- | ---: | ---: | ---: |
| Pipeline, open expression form | 0/6 | 0/6 | 0/6 |
| Pipeline, annotated bindings | 0/6 | 3/6 | 6/6 |
| Double or triple, same signature | 0/12 | 0/12 | 6/12 |

The plain control guessed nonexistent names. The open prompt emitted
method chains without annotated bindings and never activated projection.
With explicit types, name projection produced all 18 hidden identifiers.
Five wrappers compiled. Three passed (two hex, one letters). The other
three used literals instead of forwarding arguments, including one
out-of-range u16. All twelve same-signature attempts with name projection
alone hit the 512-token limit.

With local argument constraints, only one in-scope value matched at
each stage of the pipeline. All six wrappers passed. All twelve
same-signature wrappers compiled, but each library's double and triple
prompts selected the same function. Names and types carry no information
about which opaque function implements each behavior. Some generated
wrappers included comments despite the formatting instruction. The
score measures functional correctness, not exact formatting. Fresh
random names can change the results.
