//! Criterion benchmarks for the shared CubeCL GGUF kernels.
//!
//! Run with `cargo bench --features kernel-bench --bench portable`. The default
//! backend is CUDA when compiled in. Set `BURN_GGUF_BENCH_DEVICE` to select
//! another compiled backend, such as `metal` or `vulkan`.
//! Filter by `portable/<backend>/matmul` to compare the existing, untiled,
//! and trait-based matmul launches.
//! The CUDA suite includes E4M3 and E5M2 when FP8 MMA and NVRTC 12.4 or newer
//! are available.
use criterion::{BenchmarkId, Criterion, Throughput};
use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};

#[path = "support/bench_device.rs"]
mod bench_device;
#[path = "support/portable_kernels.rs"]
mod portable_kernels;

fn bench(c: &mut Criterion) {
    let default_backend = if cfg!(feature = "cuda") {
        "cuda"
    } else if cfg!(all(feature = "metal", target_os = "macos")) {
        "metal"
    } else {
        "vulkan"
    };
    let backend =
        std::env::var("BURN_GGUF_BENCH_DEVICE").unwrap_or_else(|_| default_backend.into());
    let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
    config.compilation.cache = true;
    CubeClRuntimeConfig::try_set(config);
    let runtime = bench_device::device(&backend).expect("portable benchmark backend");
    let device = runtime.device();
    let kernels = portable_kernels::cases(device);
    let mut group = c.benchmark_group(format!("portable/{backend}"));
    for kernel in kernels {
        group.throughput(Throughput::Elements(kernel.output_elements()));
        group.bench_function(BenchmarkId::new(kernel.name, &kernel.workload), |b| {
            kernel.warm_up();
            b.iter_custom(|iterations| kernel.measure(iterations));
        });
    }
    group.finish();
    device.sync().expect("finish portable benchmarks");
    #[cfg(feature = "vulkan")]
    if let bench_device::BenchDevice::Vulkan(runtime) = runtime {
        runtime.finish().expect("finish Vulkan benchmark runtime");
    }
}

criterion::criterion_group!(benches, bench);
criterion::criterion_main!(benches);
