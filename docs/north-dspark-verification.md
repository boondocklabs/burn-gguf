# North Mini Code DSpark verification on RTX 4090

Adaptive scheduling is the default for compatible CUDA graph targets
with seven proposals and at least 256 decode steps after prefill. Widths
four and eight use expert grouping by default. Extra graphs cost time and
memory at the start of each request. Use `draft.set_verification_width(2)?`
to keep the previous behavior, for example when expecting early stopping.

## Default verification benchmark

On the RTX 4090 at `ryzen.local`, we compared an unconfigured Q8_0
companion with the same companion pinned to width two and the North
Q4_K_M target running alone. Rates are decode tokens/s after prefill,
including request-local graph setup. Each budget used the three prompts
below, one warmup and two measured runs per prompt and mode.

| Decode steps | Serial greedy | Fixed 2 | Default | Gain over fixed 2 | Gain over serial |
|---:|---:|---:|---:|---:|---:|
| 256 | 241.7 | 292.3 | 296.8 | +1.5% | +22.8% |
| 1,024 | 239.3 | 304.0 | 326.7 | +7.5% | +36.5% |

All 23,076 token IDs from the 36 speculative runs matched serial greedy
decoding, including warmups and the first prediction. At 256 steps the
default used only widths two and four. At 1,024 it used all four widths.

## Earlier verification and grouping experiments

Each case used one prompt from the previous North suite (Python LRU cache,
Rust bounded queue, TypeScript REST client), greedy sampling, and 1,024
decode tokens after the first target prediction. Each mode ran once to
warm up and then twice per prompt in rotating order. Numbers are total
tokens divided by total time across the six measured runs. The process
kept model weights resident and started each request with fresh graphs.
Wall includes prefill. Decode includes draft work, confidence readback,
verification, graph setup and commit. Steady timing starts at the first
block boundary after eight output tokens. Rates are in tokens/s.

| Seven proposals | Wall | Decode | Steady | Decode change | Commits/draft |
|---|---:|---:|---:|---:|---:|
| Fixed 2 | 301.8 | 304.4 | 308.3 | baseline | 2.688 |
| Fixed 2, force grouping | 299.0 | 301.5 | 305.3 | −0.94% | 2.688 |
| Adaptive, no grouping | 318.3 | 321.3 | 334.6 | +5.55% | 2.688 |
| Adaptive, group 4 and 8 | 321.3 | 324.3 | 339.8 | +6.55% | 2.688 |

| Prompt | Fixed 2 | Adaptive | Combined |
|---|---:|---:|---:|
| Python | 318.6 | 346.3 | 352.9 |
| Rust | 307.7 | 329.4 | 334.0 |
| TypeScript | 288.5 | 293.0 | 292.2 |

Adaptive verification executed 322, 946, 1,376 and 84 replays at widths
1, 2, 4 and 8. It checked 8,390 rows in 2,728 calls, compared with 7,484
rows in 3,742 calls at fixed width two. Both committed 6,144 tokens.
The improvement came from reducing replay count even after paying for
906 additional speculative rows. The incremental gain from grouping on
the adaptive path was about 0.9% overall and varied by prompt.

A second sweep used 256 decode tokens and the same prompts and timing
protocol. The two-graph policy recovered its capture cost by a small
margin. All modes committed 2.341 tokens per draft. The grouped kernels
also improved both wider fixed configurations, although neither beat the
width-two baseline on these prompts.

| Width | Ungrouped decode tokens/s | Grouped decode tokens/s |
|---|---:|---:|
| Fixed 2 | 292.9 | not measured in this sweep |
| Fixed 4 | 274.8 | 282.6 |
| Fixed 8 | 187.0 | 200.5 |
| Adaptive 2 and 4 | 293.9 | 297.0 |

## Scheduler

The draft graph keeps the original Markov argmax and returns the seven
top probabilities and top-two logit gaps, each scaled by 1,000, alongside
the eight IDs including the anchor. This costs one extra small GPU-to-host
read per draft to choose the first width. Subsequent verifier calls only
return target predictions. Route selection never synchronizes with the CPU.

For each speculative offset the policy estimates the conditional match
probability from confidence, margin, position and a request-local moving
average updated only on tested positions. These are empirical estimates
from this model and GPU. It minimizes expected microseconds to finish the
draft by working backward from the bonus token. Each candidate pays the
full replay cost plus the optimal cost at the next offset multiplied by
the probability that all its proposals match. Rejection discards the
suffix. Committed tokens per draft are independent of width under greedy
verification, so minimizing this cost maximizes expected commits per unit
time. The policy can widen after a successful prefix. It caps the planning
horizon at the context boundary and remaining output budget.

The first policy overestimated acceptance and reached only 302.7 steady
tokens/s at 256 tokens versus 307.9 for fixed two. Deferring the confidence
read until the first two positions had been checked reached 306.5.
Recalibrating and using all four graphs improved steady throughput to
328.5 with grouping, but setup reduced decode to 278.3 versus 293.2.
Consequently the implementation retains fixed scheduling for fewer than
256 decode tokens, pre-captures 2 and 4 for 256–767, and also captures
1 and 8 for longer budgets. These are heuristic cutoffs. A long requested
budget with an early stop still pays the full setup cost. Shorter draft
lengths and eager execution keep their existing behavior.

## Expert reuse and profiling

One warp forms one or two 32-bit membership masks by comparing actual
expert IDs across the batch. The number of preceding set bits gives a
route's ordinal within that expert. Even ordinals process the next member
when present. Odd ordinals exit. A singleton uses the original one-input
projection. Fused Q4_K gate/up shares packed loads and unpacked values
between two independent FP32 accumulations and writes to the original
route slots. This caps register growth on heavily shared experts. The
ordered down reduction stays unchanged.

A separate instrumented run recorded 48 routed layers per verification
call across fixed and adaptive runs of the three 256-token prompts. For
each ID with multiplicity m, floor(m/2) paired reads can be avoided.
Logical savings use 2 × 768 × 8 × 144 packed bytes per gate/up expert.
Hardware performance counters required administrator privileges, so
actual DRAM traffic and cache hit rates are unknown.

| Width | Calls | Mean unique IDs | Mean pairs per layer | Layer range | Logical savings per call if grouped |
|---|---:|---:|---:|---:|---:|
| 2 | 584 | 11.43 | 4.57 | 1.79–5.53 | 370 MiB (28.5%) |
| 4 | 574 | 16.47 | 10.85 | 5.95–12.16 | 878 MiB (33.9%) |
| 8 | 349 | 23.25 | 24.75 | 17.30–26.60 | 2,004 MiB (38.7%) |

At width two only 1.10 of the 4.57 shared IDs were at equal rank.
The lowest and highest overlap were in routed layers 0 and 26, indexed
from zero. Selecting the last 39 or the 15 highest-overlap layers gave
307.9 and 308.6 steady tokens/s against 307.9 in the screening run.
Splitting gate and up sequentially reduced register use to 48 but failed
to improve throughput. Two warps per workgroup for the masked kernel
also failed to improve width two. Assigning separate warps to gate and
up for shared rows reached 308.3 versus 308.5. These experiments yielded
no reliable reason to hard-code layer IDs.

Nsight Systems 2025.5.2 traced individual CUDA graph nodes separately
from throughput measurements. Each row compares ungrouped with grouped
on the same 96-token Python case. Verifier latency is the median GPU span
of the 617-kernel target graph. Gate/up reports mean kernel duration.

| Width | Replays per mode | Verifier ms | Gate/up µs | Registers/thread |
|---|---:|---:|---:|---:|
| 2 | 53 | 4.737 → 4.628 | 25.38 → 25.55 | 40 → 56 |
| 4 | 40 | 6.654 → 6.326 | 42.59 → 38.44 | 40 → 56 |
| 8 | 37 | 10.698 → 10.031 | 79.15 → 65.95 | 40 → 56 |

Across the long combined runs, mean adaptive verifier host times including
readback were 4.08, 4.80, 6.69 and 11.01 ms at widths 1, 2, 4 and 8.
The width-two trace alone suggested a small GPU gain, but the repeated
end-to-end comparison favored the existing kernel.

## Validation

In the earlier experiments, all 36 long outputs matched the serial target
on every ID, including the first prediction. All 63 short outputs also
matched their serial prefixes. The integration test
compares the default at three budgets, shorter drafts, an explicit opt-out
and six fixed configurations against serial decode on a 4,093-token
prompt through sliding-window wrap and graph recapture. The masked kernel
is tested against generic projections with disjoint, reversed, repeated
and invalid expert IDs. The Metal build passed the six host tests. GPU
parity was tested on CUDA only.

```sh
export NORTH_GGUF=/path/to/North-Q4_K_M.gguf
export NORTH_DSPARK=/path/to/dspark.gguf
cargo test --release --lib -- dspark
cargo test --release --lib -- dspark --ignored --test-threads=1
cargo test --release --test north_dspark -- --ignored --nocapture
```
