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

For model comparisons, record the checkpoint and quant, GPU and backend,
prompt token count, prefill chunk size, and measured decode window. Report
steady decode separately from loading and prefill.
