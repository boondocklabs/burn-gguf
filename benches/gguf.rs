use burn_gguf::{GgufLoader, burn::tensor::Device};
use criterion::Criterion;
use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
use std::{env, hint::black_box};

#[cfg(all(target_os = "macos", feature = "metal", feature = "ane"))]
#[path = "support/ane_ffn.rs"]
mod ane_ffn;
#[path = "support/checkpoints.rs"]
mod checkpoints;
#[path = "support/cpu.rs"]
mod cpu;
#[path = "support/kernels.rs"]
mod kernels;
#[cfg(feature = "kernel-bench")]
#[path = "support/model_kernels.rs"]
mod model_kernels;
#[path = "support/model_layers.rs"]
mod model_layers;
#[path = "support/packed.rs"]
mod packed;

fn finish_upload(device: &Device) {
    device.sync().unwrap();
    #[cfg(all(target_os = "macos", target_arch = "aarch64", feature = "metal"))]
    burn_gguf::metal_upload::finish(device).unwrap();
}

#[path = "support/bench_device.rs"]
mod bench_device;

fn bench(c: &mut Criterion) {
    let (dir, fixture_path) = cpu::fixture();
    let tokenizer_path = cpu::tokenizer(dir.path());
    cpu::cpu(c, &fixture_path, &tokenizer_path);
    let north_path = env::var("BURN_GGUF_BENCH_NORTH_MODEL").ok();
    let qwen_path = env::var("BURN_GGUF_BENCH_QWEN3_MODEL").ok();
    let startup_path = env::var("BURN_GGUF_BENCH_STARTUP_MODEL").ok();
    let ane_path = env::var("BURN_GGUF_BENCH_ANE_MODEL").ok();
    let Some(name) = env::var("BURN_GGUF_BENCH_DEVICE").ok() else {
        assert!(
            north_path.is_none()
                && qwen_path.is_none()
                && startup_path.is_none()
                && ane_path.is_none(),
            "set BURN_GGUF_BENCH_DEVICE=cuda|metal|vulkan to enable GPU model benchmarks"
        );
        return;
    };
    let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
    config.compilation.cache = true;
    CubeClRuntimeConfig::try_set(config);
    let runtime = bench_device::device(&name).expect("benchmark device");
    let device = runtime.device();
    finish_upload(device);
    let loader = GgufLoader::open(&fixture_path).unwrap();
    c.bench_function("gpu/synthetic_weight_resident/q4_0", |b| {
        b.iter(|| {
            let w = loader.tensor_gpu("q4_0", device).unwrap();
            finish_upload(device);
            black_box(w)
        })
    });
    let mut group = c.benchmark_group("gpu/synthetic_projection");
    for n in [1, 32] {
        kernels::gpu_case(&mut group, &loader, device, "q4_0", n);
        kernels::gpu_case(&mut group, &loader, device, "f32", n);
    }
    group.finish();
    let all_kernels = env::var_os("BURN_GGUF_BENCH_ALL_KERNELS").is_some();
    if all_kernels || env::var_os("BURN_GGUF_BENCH_ROUTED_FIXTURE").is_some() {
        kernels::routed_fixture(c, device);
    }
    if all_kernels || env::var_os("BURN_GGUF_BENCH_K_FIXTURE").is_some() {
        kernels::k_projection_fixture(c, device);
    }
    if env::var_os("BURN_GGUF_BENCH_IQ_TILES").is_some() {
        kernels::iq_tiles(c, device);
    }
    if all_kernels {
        packed::bench(c, device, name == "cuda");
        #[cfg(feature = "kernel-bench")]
        if name == "cuda" || name == "metal" {
            model_kernels::bench(c, device, name == "cuda");
        }
    }
    if all_kernels || env::var_os("BURN_GGUF_BENCH_MODEL_LAYERS").is_some() {
        model_layers::bench(c, device);
    }
    let kernels = env::var_os("BURN_GGUF_BENCH_SKIP_PROJECTIONS").is_none();
    if let Some(path) = north_path {
        checkpoints::north(c, device, &path, kernels);
    }
    if let Some(path) = qwen_path {
        checkpoints::qwen3(c, device, &path, kernels);
    }
    if let Some(path) = startup_path {
        let tok = env::var("BURN_GGUF_BENCH_TOKENIZER").expect("set BURN_GGUF_BENCH_TOKENIZER");
        checkpoints::startup(c, device, &path, &tok);
    }
    if let Some(path) = ane_path {
        #[cfg(all(target_os = "macos", feature = "metal", feature = "ane"))]
        {
            assert_eq!(name, "metal", "ANE comparison requires Metal");
            ane_ffn::bench(c, device, &path).unwrap();
        }
        #[cfg(not(all(target_os = "macos", feature = "metal", feature = "ane")))]
        panic!("model {path}: ANE comparison requires macOS with --features metal,ane");
    }
}

criterion::criterion_group!(benches, bench);
criterion::criterion_main!(benches);
