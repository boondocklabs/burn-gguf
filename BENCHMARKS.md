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


Open-ended code generation benchmarks and language-specific DAG
profiles now live with the Rust adapter in the Infer workspace.

## Qwen4-35B-A3B on RTX 4090

### Aligned INT8 activation loads at 1K

The [INT8 packer](src/kernel/int8_matmul.rs) places each MMA lane's four
activation words together. One aligned 128-bit load replaces two 64-bit
loads. The code order changes only in the temporary activation buffer.

On `ryzen.local`, the warm prefill median improved **0.76%** in the first
comparison and **0.66%** with the order reversed. Both builds used the
[same fixture](#optimized-1k-run), F16 KV, FP8 dense projections, INT8
experts, two 512-token chunks and CUDA graph decode. Each process ran
one first-use trial followed by five or nine timed warm trials.

| Run order | Build | First prefill ms | Warm prefill tok/s | Warm decode tok/s |
| --- | --- | ---: | ---: | ---: |
| A then B, 5 warm | A · `d10eec2` | 1,127 | 6,355.10 | 149.76 |
| | B · aligned | 1,133 | 6,403.16 | 149.90 |
| B then A, 9 warm | B · aligned | 1,114 | 6,620.51 | 148.65 |
| | A · `d10eec2` | 1,145 | 6,576.92 | 148.71 |

Between-run variation exceeded the gain. Pooling all 14 warm trials per
build gives 6,522.66 → 6,534.75 prefill tok/s and 148.75 → 148.76 decode
tok/s. The aligned result reaches 89.3% of the [earlier llama.cpp
measurement](#llamacpp-comparison-at-1k), which used a different trial policy.

In separate Nsight Systems traces of the second prompt, 80 gate/up
calls fell from 31.91 to 30.41 ms and 80 down calls from 16.73 to
16.32 ms. Total expert projection time fell **3.9%**, from 48.64 to
46.73 ms. FP8 projections stayed near 37.8 ms.

All 104 logit vectors were byte-identical to `d10eec2`. Graph and eager
decode agreed exactly at 1K and over 16 steps crossing the sparse
attention transition.

### Vectorized DeltaNet and batched mixing at 1K

On `ryzen.local`, warm prefill improved **9.0%** over a back-to-back
run of `b805ac0`, or **5.1%** over the earlier F16 result below.
Both builds used F16 KV, FP8 dense and INT8 expert prefill, two
512-token chunks and CUDA graph decode. The [same fixture](#optimized-1k-run)
fed 104 fixed decode inputs with the last 96 timed. The warm columns
show medians of trials 2–6 with `QWEN4_BENCH_TRIALS=6` and
`QWEN4_BENCH_KV=f16`. Model loading is excluded.

| Build | First 1K prefill ms | Warm prefill ms | Warm prefill tok/s | Warm decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| F16 baseline | 384 | 169.40 | 6,044.88 | 148.76 |
| Vector loads and fused mixing | 1,247 | 155.44 | 6,587.80 | 149.76 |

The first 1K trial was slower with the new kernels. The warm result
reaches 90.1% of the [earlier llama.cpp run](#llamacpp-comparison-at-1k)
at 7,314.59 tok/s. That comparison uses a different run and trial policy.

The [DeltaNet loop](src/model/qwen/qwen35/kernel.rs) reads four adjacent
coordinates per lane. The [mixer](src/model/qwen/flash_next/qwen4/mixer.rs)
combines the four streams across a batch, and RMS normalization reuses
four weight rows across tokens. The [host n-gram lookup](src/model/qwen/flash_next/ngram.rs)
resolves 128 shard names once per chunk for 8,192 row reads.

Nsight Systems measured the second 1K trial separately. DeltaNet's
recurrent loop fell from 26.91 to 20.71 ms and four-wide F32 copies
from 5.79 to 0.72 ms. The trace contained 6,175 GPU kernel launches,
down from 7,556. INT8 experts (48.60 ms) and FP8 projections (37.77 ms)
remain the largest costs. Tests of smaller INT8 unroll factors and extra
token warps did not justify changing the existing schedule.

The fused reductions change floating-point rounding. On the fixed
decode inputs, 102 of 104 top tokens matched the baseline and all 104
baseline winners were in the new top five. Mean logit cosine similarity
was 0.9843 (minimum 0.9222). F16 graph and eager logits matched exactly
on these inputs and on 16 steps crossing the sparse attention transition.

### F16 KV cache at 1K

The Qwen4 decoder honors `LoadOptions::kv_f16` and defaults to F16.
On `ryzen.local`, F16 increased warm prefill throughput by **11.1%**.
The same binary ran both cache types with FP8 dense and INT8 expert
prefill, 512-token chunks, and CUDA graph decode. Each row is the median
of five warm trials after one setup trial. Peak total GPU memory was
sampled every 200 ms during each six-trial run.

| KV storage | Prefill ms | Prefill tok/s | Decode tok/s | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| F32 | 181.47 | 5,642.73 | 148.56 | 23,657 |
| F16 | 163.35 | 6,268.86 | 149.94 | 23,507 |

The ten full-attention layers each store two KV heads of width 256.
At the initial capacity of 2,048 positions, one cache uses 40 MiB in
F16 or 80 MiB in F32. Total GPU usage also includes the forked decode
session, weights, temporary buffers and allocator reservations.
The DeltaNet state and sparse attention index stay in F32.

F16 and F32 agreed on the top token for 102 of 104 fixed decode inputs.
The F32 winner was in the F16 top five at every step. Mean full-logit
cosine similarity was 0.9844 (minimum 0.8452). This fixture does not
measure general generation quality. F32 reproduced the previous build's
logits byte for byte. F16 graph and eager logits matched exactly at 1K
and for 16 steps crossing the sparse attention transition.

To repeat the comparison, use the [1K fixture](#optimized-1k-run) and
run the example twice with `QWEN4_BENCH_TRIALS=6` and
`QWEN4_BENCH_KV=f32` or `QWEN4_BENCH_KV=f16`. Earlier Qwen4 results
used F32 KV unless otherwise indicated.

### FP8 and INT8 projection tuning at 1K

On `ryzen.local`, warm prefill throughput increased **13.2%**. Both builds
ran back to back with the [same 1K fixture](#optimized-1k-run), 512-token
chunks and CUDA graph decode. Set `QWEN4_BENCH_TRIALS=6` and exclude the
first 1K trial for setup. The table reports medians of the remaining five.

| Build | Prefill ms | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: |
| DeltaNet baseline (`a9c5930`) | 206.29 | 4,963.85 | 149.61 |
| Tuned projections | 182.18 | 5,620.92 | 149.63 |

The [FP8 launcher](src/packed/typed/fp8.rs) uses one warp per narrow
output tile on Ada. For a 512-token chunk, a four-row projection now
launches 64 blocks instead of eight. Each block processes eight tokens
for up to 32 output rows and 16 tokens for 33–256 rows. Complete token
tiles also skip bounds checks in the inner loop.

The [INT8 expert schedule](src/packed/typed/tensor_core.rs) uses groups
of 16 routes for this chunk size on Ada. The 4,096 routes average 16
per expert. Busy experts span multiple groups in the same token order.

Separate Nsight Systems traces of the second 1K trial showed these GPU
times. The INT8 kernels used 149 registers per thread, down from 186
for gate/up and 185 for down. Most of the INT8 gain came from down.

| Projection kernels | Calls | Before (ms) | After (ms) |
| --- | ---: | ---: | ---: |
| FP8 dense | 1,284 | 56.91 | 37.84 |
| INT8 expert gate/up | 80 | 32.04 | 31.95 |
| INT8 expert down | 80 | 19.73 | 16.73 |

The full logits for all 104 fixed decode inputs matched the baseline
byte for byte. Graph and eager decode also matched exactly on these
inputs and on 16 steps crossing the sparse attention transition.

### DeltaNet prefill at 1K

On `ryzen.local`, warm prefill throughput improved **14.5%** with the
same FP8 dense and INT8 expert paths. These are fresh runs of the
[1K fixture](#optimized-1k-run) with 512-token chunks. Each run excludes
the first 1K trial for shape setup. Earlier tables include that trial.

| Build | Warm trials | Median prefill ms | Median prefill tok/s | Median decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| FP8/INT8 baseline (`e053aac`) | 3 | 235.4 | 4,350.04 | 149.00 |
| Shared DeltaNet preparation | 3 | 207.3 | 4,940.77 | 148.67 |
| Shared preparation and tiled convolution | 4 | 205.6 | 4,981.89 | 148.91 |

The [DeltaNet kernels](src/model/qwen/qwen35/kernel.rs) normalize Q and K
once per token and key head, then store the two value heads' decay and
beta gates alongside them. All 128 output coordinates reuse these values.
This path requires grouped 128-wide heads, two value heads per key head,
32-lane planes and at least 32 tokens. Convolution runs independent
32-token tiles. Only the last tile writes the next history.

Separate Nsight Systems traces of the second 1K trial showed recurrence
falling from 56.15 ms to 25.69 ms including 0.39 ms of preparation.
Convolution fell from 4.81 ms to 0.63 ms. Dense FP8 projections took
56.9 ms, routed INT8 projections 51.8 ms and attention 19.6 ms.

All 104 full logit vectors after the 1K prompt matched the saved
`e053aac` output byte for byte. Graph and eager decode also matched
exactly at those positions and on 16 steps after a 2,041-token prompt
crossing the sparse attention transition. The convolution and recurrence
CUDA tests cover partial tiles and compare final cache state.

### llama.cpp comparison at 1K

On `ryzen.local`, llama.cpp processed the prompt **1.74× faster** and
burn-gguf decoded **11.6% faster**. Each column shows the median of
three trials. Peak memory is total GPU usage sampled every 200 ms.

| Engine | KV | Prefill ms | Prefill tok/s | Decode tok/s | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| burn-gguf `e053aac`, FP8 dense and INT8 experts | F32 | 244.2 | 4,193.90 | 149.35 | 23,589 |
| llama.cpp `edec462cc`, CUDA Flash Attention | F16 | 140.0 | 7,314.59 | 133.82 | 20,853 |

The llama.cpp run used a C++ harness linked against build 12525. It
loaded a benchmark-only repack of the same Q4_0 experts and Q8_0
projections through the existing `qwen4exp` loader. The repack mapped
tensor names and metadata, reordered linear attention heads, converted
norm and decay parameters, and concatenated the host n-gram shards.
All 40 decoder layers ran on the GPU. The original burn-gguf file
exceeds llama.cpp's tensor name limit.

Both runs used the [same fixture](#optimized-1k-run), a 128-token warmup
with eight decode steps, two synchronized 512-token prompt batches
without logits, and 104 fixed decode inputs with full logits returned
to the host. Only the last 96 decode steps were timed. llama.cpp used
a 2,048-token context and batch and microbatch sizes of 512. Its three
prefill times were 206.6, 139.7 and 140.0 ms. Decode rates were 136.17,
133.82 and 133.57 tok/s.

The two engines chose the same highest-scoring token on all 104 inputs.
Mean logit cosine similarity was 0.9743 (minimum 0.8243). This checks
one text fixture with different KV precisions. It does not establish
equivalence for free generation or longer contexts.

### FP8 dense and INT8 expert prefill at 1K

On Ryzen's RTX 4090 the Qwen4 Q4_0 checkpoint reached **4,193.90 prefill
tok/s** with the same [1K benchmark](#optimized-1k-run) and two 512-token
chunks. The median improved 2.26× over the FP16 build. Both versions use
the original packed weights at decode time.

| Prefill path | Seconds for 1,024 tokens | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: |
| FP16 (`f8e6ae8`) | 0.551 | 1,858.05 | 149.45 |
| FP8 dense and INT8 experts | 0.244 | 4,193.90 | 149.35 |

The three prefill times were 1.448, 0.244 and 0.234 seconds. The first
trial included setup for new shapes. Loading and packing the weights are
outside the timed region. Peak total GPU memory sampled every 200 ms during
these trials was 23,589 MiB. The separate verification run reached
23,793 MiB including the extra cache branch. The reduced headroom matters
for longer prompts. In chat, `--prefill-precision default` selects the earlier
FP16 path and skips the FP8 weight cache.

Nsight Systems traces of the second 1K prompt showed dense projection
kernel time falling from 238.4 to 57.5 ms and routed projections from
190.7 to 53.7 ms. Activation packing added 5.5 ms. DeltaNet recurrence
took 56.2 ms and attention prefill took 19.7 ms. The dense kernels use
row-scaled E4M3 operands. The routed kernels group tokens by expert,
unpack Q4_0 codes and correct the INT8 dot products for each block's
scale and zero point. Neither path requires a new GGUF file.

Compared with saved FP16 logits on 104 fixed decode inputs, the top
token matched at 103 positions and was in the top five at all 104.
Mean logit cosine similarity was 0.9737 (minimum 0.8190). These are
fixture checks and generation can differ. Using the new prefill for
both branches, graph and eager logits matched exactly on all 104 steps
and on 16 steps spanning the sparse attention transition.

### Grouped Q4_0 expert prefill at 1K

On Ryzen's RTX 4090, grouping token routes by expert and using the existing
FP16 tensor-core kernels with FP32 accumulation raised median prefill from
849.52 to **1,858.05 tok/s** (2.19×). The GGUF file is unchanged. The
[benchmark command](#optimized-1k-run) uses 1,024 fixed prompt tokens,
a 128-token warm-up and three trials. Times exclude loading and tokenization.

| CUDA prefill | Chunk | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: |
| Previous build (`4bc5c5f`) | 128 | 849.52 | 149.76 |
| Grouped tensor cores | 512 | 1,858.05 | 149.45 |
| Grouped tensor cores, single chunk experiment | 1,024 | 1,850.29 | 149.26 |

The 512-token trials took 1.038, 0.551 and 0.549 seconds. A single
1,024-token chunk took 2.025, 0.553 and 0.512 seconds. We kept 512
because it had lower first-use overhead and similar median throughput.
The first trial for each size includes compilation and tuning of new shapes.

Separate Nsight Systems traces of the second 1K prompt on each build
show where the GPU time went. Times are sums of kernel durations in ms.

| Kernel family | Previous build | Grouped, 512 tokens per chunk |
| --- | ---: | ---: |
| Routed expert projections | 780.9 | 190.7 |
| Dense tensor-core projections | 264.8 | 238.4 |
| DeltaNet recurrence | 57.3 | 54.8 |
| Attention prefill | 22.5 | 19.6 |

For comparison, the [North benchmark](#north-mini-code-on-rtx-4090)
reported 15,456 tok/s, or about 66 ms for the whole prompt. North uses
prepacked FP8 dense projections and block-scaled INT8 routed projections.
Qwen4 unpacks Q8_0 dense and Q4_0 expert matrices into FP16 operands during
execution. Its 30 recurrent layers also update state sequentially along
the token dimension. These measurements use different models and fixtures.

The 512-token build matched the previous build's top token on all 104 fixed
decode inputs. Mean cosine similarity across logit vectors was 0.9946
(minimum 0.9388). The precision and chunk changes can affect sampling.
With the updated prefill, graph and eager logits matched exactly over the
104 steps and the 16-step sparse handoff check.

### Routed Q4_0 and mixer optimization at 1K

Median throughput over three trials on Ryzen's RTX 4090 using the same
Q4_0 file and [1K benchmark](#optimized-1k-run). Each trial times 96
decode steps with full logit readback after eight setup and warm-up steps.

| CUDA graph implementation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Paired Q8_0 projections (`afc0acd`) | 849.52 | 133.82 |
| Plus routed Q4_0 kernel | 851.62 | 142.57 |
| Plus fused mixer | 849.52 | **149.76** |

The final three trials reached 149.76, 149.80 and 149.09 decode tok/s.
The first eight steps took 0.999, 0.220 and 0.220 seconds respectively.
Steady decode improved 11.9% over `afc0acd`.

A separate Nsight Systems profile of `afc0acd` with CUDA graph node tracing
recorded 2,080 kernels and 7.26 ms of summed GPU kernel time per replay
across 102 replays. The 40 routed gate/up projections took 0.878 ms and
the 40 down projections took 0.424 ms per token. The
[routed kernel](src/packed/simd32/routed_q4.rs) now reads four Q4_0
blocks per warp, sharing a scale across eight lanes. The
[mixer](src/model/qwen/flash_next/qwen4/mixer.rs) computes the sigmoid
gates, four-stream average and residual scales in one launch.

Grouping four products per scale changes FP32 rounding. Compared with
saved logits from `afc0acd`, all 104 top tokens matched and minimum cosine
similarity exceeded 0.99999999999. Graph and updated eager logits matched
exactly for 104 steps at 1K and 16 steps starting at 2,041 tokens across
the transition to sparse attention. These checks use one fixed fixture.

### Tuned CUDA graph decode at 1K

With the same RTX 4090, Q4_0 checkpoint, prompt and 96 timed steps as
the initial graph benchmark, median steady decode reached **133.82 tok/s**,
up 24.4% from `4c437e4`. The three trials measured 134.05, 132.89 and
133.82 tok/s. The first eight steps including setup took 1.161, 0.205
and 0.220 seconds respectively.

| CUDA graph version | Median prefill tok/s | Median decode tok/s |
| --- | ---: | ---: |
| Initial graph | 848.65 | 107.56 |
| Unrolled Q8_0 loads | 847.72 | 111.07 |
| Unrolled loads, paired projections, tuned RMS and attention | 849.52 | 133.82 |

A separate Nsight Systems trace of the initial graph recorded 2,368 GPU
kernels per replay. The 80 mixer injection projections took 0.53 ms/token,
four-row RMS normalization took 0.50 ms/token and ten attention partition
kernels took 0.82 ms/token. These are instrumented kernel timings.
The tuned decoder schedules small projections alongside larger ones in
the same grid, keeps four normalized input rows in registers during RMS
reduction and uses 64-key attention tiles for 1,025–2,048 keys.

With `QWEN4_BENCH_VERIFY=1`, the maximum absolute logit difference from
the updated eager decoder was zero for all 104 steps at 1K and all 16
steps spanning the sparse handoff. Compared with saved eager logits from
`749def3`, all 104 top tokens matched and minimum cosine similarity
exceeded 0.9999999999. See the reproduction command under
[Optimized 1K run](#optimized-1k-run).

### Initial CUDA graph decode at 1K

On the same RTX 4090 with the same Q4_0 fixture and benchmark settings as
the batched run below, CUDA graph replay increased median steady decode
throughput by **2.88×**. The eager row is from the earlier run at `749def3`.

| Decoder | Prefill tok/s | Prefill seconds | Decode tok/s | Seconds for 96 decode tokens |
| --- | ---: | ---: | ---: | ---: |
| Batched, eager decode | 846.71 | 1.209 | 37.33 | 2.572 |
| Batched, CUDA graph decode | 848.65 | 1.207 | 107.56 | 0.893 |

Each of three trials forked the cache after 1,024 prompt tokens, ran two
uncaptured steps and 102 replays, and read back all logits on every step.
The first eight steps, including warm-up and capture, took 1.052, 0.226 and
0.227 seconds respectively. The remaining 96 steps reached 107.78, 107.56
and 107.52 tok/s. Setup can dominate short replies.

The [Qwen4 session](src/model/qwen/flash_next/qwen4/graph.rs) reuses North's
dynamic KV writes and grouped-query attention. It refreshes the host n-gram
and rotary inputs each step. At 2,048 cached tokens it pools the accumulated
index keys and switches to eager execution before cache growth and sparse
attention. Direct calls to `DecoderModel::append` remain eager.

Set `QWEN4_BENCH_VERIFY=1` for a separate comparison with eager decode.
The top token matched at 104/104 positions after the 1K prompt and 16/16
after a 2,041-token prompt spanning the transition. Maximum absolute logit
differences were 0.000142 and 0.0000134 respectively.

### Optimized 1K run

Single-sequence medians over three trials per version on the same RTX 4090,
with the same weights and token IDs. The baseline is a fresh run of the
decoder at `b5d3945`. Both runners used 128 prompt and eight decode warm-up
tokens before the trials. The longer baseline sweep below uses one trial,
so its initial compilation and tuning costs have more influence.

| Decoder | Prefill chunk | Prefill tok/s | Prefill seconds | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 32 | 25.10 | 40.802 | 24.81 |
| Batched | 128 | 846.71 | 1.209 | 37.33 |

The optimized decoder batches prompt projections, n-gram convolution,
attention and expert execution. It skips the output head for prompt chunks
whose logits are discarded. Dense prefill uses FP16 tensor-core operands
where supported. The 256-expert router and weighted reduction share kernels
with North. This run used F32 KV.

The comparison between the baseline and batched eager decoder also replayed the same 104 fixed decode inputs outside the
timed section. The highest-scoring token matched at all 104 positions. Mean
cosine similarity of the full logit vectors was 0.9928. This checks one
fixture and does not establish general model quality.

```sh
git show b5d3945:README.md > /tmp/qwen4-fixture.txt
QWEN4_BENCH_MAX_PROMPT=1024 QWEN4_BENCH_TRIALS=3 QWEN4_BENCH_KV=f32 \
  cargo run --locked --release --features chat-tui --example qwen4_bench -- \
  Qwen4-35B-A3B-Q4_0.gguf tokenizer.json /tmp/qwen4-fixture.txt
```

### Baseline before batching

Measured on Ryzen with the [Qwen4 profile](profiles/qwen4-35b-a3b.json),
Q4_0 experts, Q8_0 projections, host n-gram lookup, F32 activations and F32 KV.
The decoder at `b5d3945` processes each 32-token input chunk one token at a time.

| Prompt tokens | Prefill seconds | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 1,024 | 61.53 | 16.64 | 25.04 |
| 4,096 | 200.61 | 20.42 | 19.61 |
| 8,192 | 382.39 | 21.42 | 18.79 |
| 16,384 | 816.12 | 20.08 | 16.35 |

This is one single-sequence sweep after a 128-token prefill and eight decode
warm-up steps. The input repeats the 3,194 token IDs from the repository README
at `b5d3945`. Timing excludes tokenization and loading. Each prefill rate uses
the cumulative time from token zero to that prefix, synchronizing every 512
tokens. First-use overhead for new shapes can still contribute. At each
boundary the runner clones the cache and feeds 104 fixed tokens, timing the
last 96 with full logits readback. Decode time is excluded from prefill.
The highest total GPU memory reading at five-second intervals was 23,711 MiB,
including the desktop and the benchmark's extra cache state.

```sh
git show b5d3945:README.md > /tmp/qwen4-fixture.txt
cargo run --locked --release --features chat-tui --example qwen4_bench -- \
  Qwen4-35B-A3B-Q4_0.gguf tokenizer.json /tmp/qwen4-fixture.txt
```

### Baseline CUDA profile

A separate Nsight Systems 2026.5.2 run traced one 32-token prefill followed
by eight untimed decode steps and 16 measured steps. Prefix lengths below
are positions before the 32-token chunk. These instrumented samples explain
the workload and are separate from the throughput sweep.

| Prefix | Operation | Kernels/token | GPU kernel ms/token | Wall ms/token | Device-to-host copies/token |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | Decode | 2,773 | 9.96 | 41.25 | 2 |
| 2,304 | Prefill | 2,927 | 10.35 | 41.58 | 10.03 |
| 2,304 | Decode | 2,938 | 10.94 | 43.12 | 12 |

The first short prefill trace included a 1.97-second gap and is omitted.
For sparse decode, 65% of kernel launch calls started after the preceding
GPU kernel ended. Matching CUDA API calls to kernels by correlation ID
and summing those positive delays gave 22.31 ms/token. This includes
host work and waits. CUDA API and GPU times can overlap.

- The baseline looped over tokens before layers. The optimized
  [Qwen4 decoder](src/model/qwen/flash_next/qwen4.rs) batches projections
  and routed experts across prompt tokens.
- [Sparse attention](src/model/qwen/flash_next/qsa.rs) reads scores back
  to the host for selection and gathers keys and values in each of ten
  attention layers. The extra ten readbacks match the trace. The sparse
  decode sample spent only 0.084 ms/token on all GPU copies combined.
  Device-side selection could remove host dependencies and allow more
  CUDA graph replay.
- [North's expert reduction](src/kernel/routed.rs) accepts Qwen4's eight
  selected expert outputs. The fused Q4_K/Q6_K down projection requires
  additional Q4_0 support. The compact top-k path was
  extended from 128 to 256 experts for Qwen4.
