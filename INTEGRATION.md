# Use burn-gguf in a Rust project

Check out burn-gguf next to your Rust project. Add the dependency to your
package manifest and put the patches in your workspace root manifest. These
patches select the vendored CubeCL and Burn dispatch crates used by burn-gguf.

```toml
[dependencies]
burn-gguf = { path = "../burn-gguf" }

[patch."https://github.com/tracel-ai/cubecl"]
cubecl = { path = "../burn-gguf/vendor/cubecl" }
cubecl-runtime = { path = "../burn-gguf/vendor/cubecl-runtime" }
cubecl-wgpu = { path = "../burn-gguf/vendor/cubecl-wgpu" }

[patch."https://github.com/tracel-ai/burn.git"]
burn-dispatch = { path = "../burn-gguf/vendor/burn-dispatch" }
```

Adjust paths relative to the manifest that contains them. Use the Burn types
re-exported by `burn_gguf::burn` to work with the same Burn revision as the
library. The default feature selects CUDA. For native Metal, set
`default-features = false, features = ["metal"]` on the dependency and use
`Device::metal()` in the example below.

Cargo features select the available runtimes. Shared CubeCL kernels check
the active device's plane operations, workgroup limits, shared memory and
supported matrix tiles at runtime. For example, partitioned attention needs
32-lane planes and an FP16 cache. Other devices use the ordinary attention
path. Use `PackedWeight::supports_gradients(&device)` to check packed
training support before enabling gradients.

For a new project, start with `cp ../burn-gguf/Cargo.lock Cargo.lock` to reuse
the tested dependency versions. Cargo updates the lockfile for your project on
the first build.

```rust
use burn_gguf::{GgufLoader, LoadOptions, burn::tensor::Device, load_text_model};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let loader = GgufLoader::open("North-Q4_K_M.gguf")?;
    let model = load_text_model(&loader, LoadOptions::default(), &Device::cuda(0))?;
    println!("{}", model.info().architecture);
    Ok(())
}
```

Point the example at your local GGUF file and run `cargo run --release` from
your project. See [`examples/north.rs`](examples/north.rs) for tokenization,
prefill, and generation.
