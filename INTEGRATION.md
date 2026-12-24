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

Each call starts a new sequence. Batched prefill writes the prompt prefix
directly into the KV buffers bound to the captured transformer. The final
prompt token runs through replay to populate the hidden vector used by the
projection graphs. Subsequent tokens use the same graphs without recapture.
One- and two-token prompts go straight to replay.

During batched prompt processing, North schema and constrained DSpark sessions
submit Burn Fusion work to CUDA at each transformer layer. This bounds
the number of queued operations used for plan matching. Submission does
not wait for GPU completion. Decode and verifier graphs keep their
original capture boundaries.

Tensor-core modes enable batching by default. With `NorthTensorCores::Off`
the session defaults to token replay. Use `with_prefill_chunk(32)` to
request batches of up to 32 tokens, or `with_prefill_chunk(1)` to replay
the entire prompt token by token.
Larger chunk sizes are capped by the session capacity and the model's
prefill workspace. Chunking does not change model precision. To select
the FP8 prefill path on compatible CUDA devices, configure North before
loading its weights.

```rust,ignore
use burn_gguf::model::cohere::{NorthConfig, NorthMiniCode, NorthTensorCores};

let mut cfg = NorthConfig::from_gguf(&loader)?;
cfg.execution.tensor_cores = NorthTensorCores::Fp8Prefill;
let mut model = NorthMiniCode::new(cfg, &device);
model.load_gguf(&loader, &device)?;
```

### Incremental token constraints

For open-ended text, supply a language adapter implementing
`schema::constraint::TokenConstraint`. It owns its tokenizer mapping,
stop conditions, syntax and symbol rules. A request-local
`ConstraintCursor` tracks committed state. Return a `Choices` subset
for typed positions or `None` to score the full vocabulary. Candidate
lists contain sorted, unique token IDs. The adapter selects among
model scores and advances only on success.

Use `NorthSchemaSession::for_constraint` and `generate_constrained`
for serial CUDA replay or `dspark::ConstrainedSession::new` and
`generate` for speculative verification. Both consume the same adapter.
The planner combines sparse and dense projection rows in a draft batch.
Screening is optional. A stateful adapter should leave its cursor enabled
so accepted proposals also advance its semantic state.

Finite syntax grammars can use `NorthSchema::compile_syntax` with Facet
structs and enums or `compile_pest` with a bounded grammar.

### Pest grammars and GPU syntax DAGs

With `north-facet`, use `NorthSchema::compile_pest` to read a grammar at
runtime or embed a file with `include_str!`. The following example factors shared prefixes so every choice can be resolved by its first byte.

```pest
file = { SOI ~ "answer=" ~ number ~ ";" ~ EOI }
number = { '1'..'9' ~ ('0'..'9'){2} }
```

```rust,ignore
use burn_gguf::model::cohere::schema::{DagSession, NorthSchema, SyntaxDag};

let schema = NorthSchema::compile_pest(include_str!("answer.pest"), "file", &tokenizer, &device)?;
let dag = SyntaxDag::from_schema(&schema)?;
let mut session = DagSession::new(&model, &dag, prompt.len() + dag.max_tokens())?;
let ids = session.generate(&prompt, dag.max_tokens())?;
```

The host parses the grammar with `pest_meta` and lowers it to a token
automaton. The selected rule describes the entire output. It supports
explicit printable ASCII literals, tabs and line endings, printable ASCII
ranges, named rules, sequences, first-byte-disjoint choices and exact
repetitions from 1 through 1024. Outer SOI and EOI are optional.
Implicit whitespace, overlapping alternatives, lookahead, variable
repetition, recursion and stack operations are unsupported. Factor
common prefixes or use a parser for those grammars.

The GPU session requires CUDA and uses greedy decoding. It can also take
a finite Facet schema or a hand-built `SyntaxDag::new` adjacency list.
Each edge consumes a model token, which may span several grammar rules.
The constructor rejects cycles, unreachable nodes, duplicate labels at
a node and missing destinations. Empty successor lists terminate a path.

For each model choice a single CUDA graph replays the transformer,
gathers legal rows from a packed edge table, projects and selects the
winner, and advances the syntax cursor. Branches share a fixed width
and pad with the last legal edge. The host checks the history at the
earliest possible forced run or leaf, using distances computed when
building the DAG. A grammar with many short runs can incur extra
synchronization.

For packed North weights, opt into speculative CUDA replay with
`DagSession::speculative(&model, &dag, capacity, 8)?`. Widths 2, 4 and 8
verify multiple positions together. Width 1 reproduces `DagSession::new`.
The GPU drafts a shortest legal path, breaking ties by token ID. The
target scores legal continuations at each position, commits through
the first disagreement and overwrites rejected KV entries on subsequent
steps. The last accepted input determines the next cache position. This
uses no draft checkpoint. Four and eight positions can share Q4_K
gate/up weights across matching expert routes. Branch-heavy workloads
can waste work on rejected proposals, so measure on representative inputs.

A separate CubeCL kernel walks a whole chain of single-successor nodes
in one launch without scoring tokens. An initial chain joins the prompt.
After a choice, runs of four or more tokens use batched prefill when
tensor cores are enabled. Shorter runs replay the transformer alone.
The previous choice enters the KV cache with the forced span, leaving
the last forced token as input to the next combined replay. A terminal
chain requires no further transformer work.

A fixed text fragment can have many legal tokenizations. Only a unique
outgoing token triggers this optimization. For fixed ASCII fragments,
`NorthSchema::compile_pest_literals` takes the same arguments as
`compile_pest` and greedily picks the longest token within each unique
byte prefix. It keeps alternatives at byte decisions. The tokenizer
must support byte fallback. Use `session.with_prefill_chunk(n)` to
limit both prompt and continuation batches to the model workspace.
To force a specific sequence,
encode the fragment once and supply those token IDs as a chain to
`SyntaxDag::new`. This restricts tokenization. FP8 prefill can also
change subsequent choices on other prompts.

### Semantic token DAGs

With `north-facet`, use the [stack machine](docs/north-semantic-constraints.md)
to filter a finite token language by lexical scope, nominal types, members
and function signatures. The following CUDA example allows either a local
integer or an external integer as the return expression.

```rust,ignore
use burn_gguf::model::cohere::schema::{
    DagSession,
    semantic::{Budget, Builder, Catalog, Op::*, Symbol, Type},
};

let ids = |s: &str| -> anyhow::Result<Vec<u32>> {
    Ok(tokenizer.encode(s, false).map_err(anyhow::Error::msg)?.get_ids().to_vec())
};
let value = |s: &str| Symbol::new("value", s);
let int = Type::Named("i32".into());
let mut api = Catalog::closed();
api.insert(value("count"), int.clone());
api.insert(value("enabled"), Type::Named("bool".into()));

let mut program = Builder::default();
program.fragment(&ids("fn f(count: i32, enabled: bool) -> i32 { ")?, [EnterScope])?;
program.fragment(&ids("let n = 1; ")?, [
    Push(int.clone()), Bind(value("n")), Expect(int),
])?;
program.reference(&api, "value", &["n"], |s| ids(&format!("{s} ")))?;
program.fragment(&ids("}")?, [EndExpect, LeaveScope])?;

let bound = program.build()?.bind(&api, Budget::default())?;
let dag = bound.to_syntax_dag(&device)?;
let mut session = DagSession::new(&model, &dag, prompt.len() + dag.max_tokens())?;
let output = session.generate(&prompt, dag.max_tokens())?;
```

Use `bound.to_schema(&device)` for the sampler path. To plug in an index,
implement `SymbolProvider::lookup`. `Providers(&[&workspace, &dependencies])`
checks sources in order after lexical scopes. Only `Lookup::Missing` falls
through. `Lookup::Unknown` preserves candidates and prevents lower-priority
bindings from hiding uncertainty. `Catalog::default()` is open and
`Catalog::closed()` treats missing keys as conclusive.

For `reference`, implement exhaustive `names` and supply all possible local
spellings. If enumeration is incomplete, use `choice` with an explicit
finite domain and attach `Resolve` and `Check` to each alternative. Unknown
lookup preserves existing edges only. The engine cannot introduce tokens
absent from the original graph. Keep providers stable during construction
and binding. Rebind after type or visibility changes and rebuild enumerated
slots after names change. The caller supplies annotations explicitly.

### CUDA semantic interpreter

`schema::semantic::DeviceStack::new(&device, capacity)` creates a private
stack with 1 through 65,536 slots per column. Call
`apply(&ops, &provider)` for one transaction. Success commits the new state,
`Ok(false)` leaves it unchanged, and malformed programs or exceeded capacity
return errors. `balanced()` checks all stack depths. The provider should
remain stable for the stack's lifetime.

Semantic operations execute on CUDA. The CPU validates program
shape, interns names and types, and supplies provider lookups and signature
tables. A CUDA block copies the last committed state into a private trial
buffer, then one lane interprets ordered instructions. The host reads the
verdict and retains the winning buffer. These launches run between model
graph replays. Finite `SemanticDag::bind` still specializes reusable DAGs on
the CPU ahead of capture.


The transactional CPU equivalent is `semantic::HostStack::default()`.
Use `Op::Require` for a unary predicate and `Op::Compare` for a binary
predicate. Adapters may supply directed pairs of nominal types via
`SymbolProvider::coercions`. The host encodes predicates and conversions
into tables for the GPU. Unknown types remain open.
