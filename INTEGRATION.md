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

## North structured generation

Enable `north-facet` alongside your GPU backend. Add `facet = "0.46.5"`,
`rand = "0.9"` and `tokenizers = "0.22.2"` to the calling crate. With a
loaded `NorthMiniCode`, its ByteLevel tokenizer and a rendered prompt, reuse
one plan across replies on the same device.

```rust,ignore
use burn_gguf::model::cohere::schema::NorthSchema;
use burn_gguf::sampling::Sampler;
use facet::Facet;

#[derive(Facet)]
struct Decision {
    accepted: bool,
    score: u8,
}

let schema = NorthSchema::compile::<Decision>(&tokenizer, &device)?;
let mut sampler = Sampler::new(Default::default(), &[])?;
let ids = model.generate_schema(&prompt_ids, &schema, &mut sampler, &mut rand::rng(), 64)?;
let json = tokenizer.decode(&ids, false).map_err(anyhow::Error::msg)?;
```

The root must be a named struct. Keys follow declaration order with no
extra whitespace. Supported fields are nested named structs, unit enums
as quoted names, booleans, `u8`, `u32` and printable ASCII strings with
quote, backslash, newline, carriage return and tab escapes. Use plain
fields and variants, with optional renaming. Custom serialization and
validation rules are outside this subset. Reset the sampler between replies.
Generation ends at the closing brace and returns an error on truncation.

The CPU compiles whole-token transitions and tracks the current state.
The GPU projects only the candidate rows from the packed output matrix.
Sampling uses the original token IDs on the CPU. Both paths skip projection
for forced tokens and bypass DSpark and chat thinking controls. The eager
`generate_schema` path batches forced tokens into the next prefill.
See the [projection benchmark](BENCHMARKS.md#north-schema-projection).

### CUDA graph replay

For repeated requests with one model and schema, create a CUDA session once
and reuse it. The capacity bounds the combined prompt and output length.
Choose the smallest practical capacity to limit KV storage and attention work.

```rust,ignore
use burn_gguf::model::cohere::schema::NorthSchemaSession;

let mut session = NorthSchemaSession::new(&model, &schema, 256)?;
for prompt in &prompts {
    sampler.reset();
    let ids = session.generate(prompt, &mut sampler, &mut rand::rng(), 64)?;
    println!("{}", tokenizer.decode(&ids, false).map_err(anyhow::Error::msg)?);
}
```

Construction warms and captures one transformer step. On the first visit
to a branching state, the session captures a projection graph reading the
normalized hidden vector and that state's exact token IDs. Each additional
state costs graph storage and an output buffer. `captured_heads()` reports
the number of such graphs. The model and schema must remain on the same
CUDA device with native graph attention enabled.

Each call starts a new sequence. Prompt and forced tokens advance the KV
cache one token per replay, without running a head until a decision is
needed. This trades batched prefill for fixed graph inputs. For a long
prompt or a single request, compare the eager path before choosing replay.

### Constraining Rust source

Use `NorthSchema::compile_syntax::<Function>(&tokenizer, &device)` with
the same generation API. A struct concatenates fields in declaration order.
An enum chooses one variant. Unit fields and unit variants contribute their
Facet names as literal text, including spaces and punctuation. For example,
`#[facet(rename = "<=")] Le` allows the two-character comparison.
Payload variants contribute the sequence of their fields.

Keep productions finite, nonempty and printable ASCII. End the root with
a delimiter so no complete output is a prefix of another. The
[small Rust grammar](src/model/cohere/schema/tests/rust_source.rs) fixes the
function signature and `if/else` structure, leaving operands, comparison
and return values to North. It validates the result with upstream `syn`
and checks behavior with `rustc` constant assertions. The grammar alone
does not guarantee correct behavior.

```sh
NORTH_FULL_MODEL=1 NORTH_GGUF=/path/to/North-Q4_K_M.gguf NORTH_TOKENIZER=/path/to/tokenizer.json \
cargo test --release --locked --features north-facet --lib \
  schema::tests::projection_benchmark -- --ignored --nocapture
```
