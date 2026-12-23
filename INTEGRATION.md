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

During batched prompt processing, North schema and DSpark Rust sessions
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

### Open Rust source files

Enable `north-rust` with CUDA for greedy Rust 2024 generation. The
model chooses the items, identifiers and bodies. There is no Facet
template to enumerate. For a chat model, append an opening Rust code
fence to the assistant prompt before tokenization.

```rust,ignore
use burn_gguf::model::cohere::schema::{NorthSchemaSession, RustGrammar};

let grammar = RustGrammar::new(&tokenizer)?;
let limit = 4096;
let mut session = NorthSchemaSession::for_rust(&model, &grammar, prompt.len() + limit)?;
let output = session.generate_rust(&prompt, limit)?;
println!("{}", output.source);
```

The session replays the full vocabulary projection, copies logits to
the CPU and checks candidates in descending score order. It re-lexes
the byte prefix to check UTF-8 and delimiter nesting, including tokens
split inside literals and comments. It invokes rust-analyzer's source
file parser at top-level semicolons and before accepting EOS or a closing
code fence. Returned IDs exclude the stop token.

For CUDA graph speculation, load North's companion DSpark checkpoint
and reuse one session across prompts. The session captures target
graphs lazily and reuses its private target and draft KV caches.

```rust,ignore
use burn_gguf::model::cohere::dspark::{DSpark, RustSession};
use burn_gguf::model::cohere::schema::RustGrammar;

let grammar = RustGrammar::new(&tokenizer)?;
let draft = DSpark::load(&model, "dspark.gguf")?;
let mut session = RustSession::new(&draft, &grammar, prompt.len() + 4096)?;
let (output, stats) = session.generate(&prompt, 4096)?;
println!("{} of {} proposals matched", stats.accepted, stats.compared);
println!("{}", output.source);
```

DSpark proposes up to seven tokens per block. The target scores the
full vocabulary in batches. The CPU checks the winning IDs in order,
fetching a row of scores only when the grammar rejects that winner.
A mismatch commits the legal target correction and discards the rest
of the draft. A valid stop ends generation immediately. The default
adaptive policy uses the session capacity to choose available widths.
Call `draft.set_verification_width(4)?` on a mutable draft before
creating the session for fixed-width verification. Graph capture adds
first-request latency. Both checkpoints must fit on the same GPU.

For adaptive verification, opt into early checks with
`session.with_draft_screening(true)`. The CPU tests cumulative draft
prefixes before choosing a width. At the first failed check or possible
stop, it reserves one final target prediction for the correction or stop.
The scheduler can then choose a smaller graph. Available widths can
still leave padding. This does not mask the draft network's vocabulary
or save work inside DSpark itself. Matched pieces reuse their prefix
checks. `shortened_blocks()` counts affected blocks in the last request.
Fixed-width sessions bypass screening.

Prefix checks are incomplete. A bad choice can leave no valid completion.
Generation fails if the top 128 candidates are rejected or the budget
expires before a valid stop. A successful parse does not check macro
expansion, types, safety or behavior. Review generated code before
compiling or running it.

### Pest grammars and GPU syntax DAGs

With `north-facet`, use `NorthSchema::compile_pest` to read a grammar at
runtime or embed a file with `include_str!`. The [Rust example](src/model/cohere/schema/tests/choose.pest)
factors shared prefixes so every choice can be resolved by its first byte.

```pest
file = { SOI ~ "fn answer() -> u32 { " ~ number ~ " }" ~ EOI }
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

Use `generate_rust` for open Rust files. It keeps the parser on the CPU
and separately rejects invalid item starts such as top-level numbers.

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

### Incremental Rust semantics

Enable `north-rust` and CUDA. Configure the grammar before creating either
`NorthSchemaSession::for_rust` or `dspark::RustSession`. Each generation starts
with fresh semantic state. The syntax-only default is `RustSemantics::Off`.
Choose `Cpu` for the reference interpreter or `Cuda` for the device stack.

```rust,ignore
use burn_gguf::model::cohere::schema::{
    RustGrammar, RustSemantics,
    semantic::{Catalog, Symbol, Type},
};
use std::sync::Arc;

let mut api = Catalog::default();
api.insert(Symbol::new("value", "options"), Type::Named("Options".into()));
api.insert(Symbol::member("Options", "enabled"), Type::Named("bool".into()));
let grammar = RustGrammar::new(&tokenizer)?
    .with_symbols(Arc::new(api))
    .with_semantics(RustSemantics::Cuda);
```

For example, the snapshot above lets the checker reject a completed
`let n: u32 = options.enabled;` and accept `let ok: bool = options.enabled;`.
Use an open catalog for partial workspace information. In particular, a
missing name can refer to a later declaration.

The incremental adapter processes completed statements and braces, using
the Rust lexer on the unfinished suffix. Existing syntax checks still
re-lex the candidate prefix. Supported cases include simple lexical
bindings, explicit primitive annotations, boolean and suffixed integer
literals, grouped expressions, nested calls, qualified paths, member and
method chains, comparisons and logical operators. A method signature lists
the explicit arguments only. Comparisons produce bool without checking
operator trait implementations. Logical operators check both operands as
bool. Unsupported expressions and nesting beyond 32 levels yield unknown. The initializer sees the previous binding.
A token can carry multiple events. Failed trials discard all stack changes
before the next candidate is scored. Draft screening remains syntactic.
Only target selection advances the semantic state.

This is an opt-in subset of Rust. Unresolved types are wildcards. The
adapter does not model pattern binding in general, imports, macro expansion,
traits, ownership, coercions, generics or complete control flow. Unsupported
shadowing or aliases can cause incorrect exclusions. A contradiction may be
discovered at a delimiter after earlier tokens have committed. The decoder
can try other candidates at that position but cannot revise the prefix.
Keep a separate compiler check for finished files.

### CUDA semantic interpreter

`schema::semantic::DeviceStack::new(&device, capacity)` creates a private
stack with 1 through 65,536 slots per column. Open Rust uses 512. Call
`apply(&ops, &provider)` for one transaction. Success commits the new state,
`Ok(false)` leaves it unchanged, and malformed programs or exceeded capacity
return errors. `balanced()` checks all stack depths. The provider should
remain stable for the stack's lifetime.

All thirteen semantic operations execute on CUDA. The CPU validates program
shape, interns names and types, and supplies provider lookups and signature
tables. A CUDA block copies the last committed state into a private trial
buffer, then one lane interprets ordered instructions. The host reads the
verdict and retains the winning buffer. These launches run between model
graph replays. Finite `SemanticDag::bind` still specializes reusable DAGs on
the CPU ahead of capture.

### Pruning typed crate constants before projection

For a complete snapshot of the allowed constants, enable indexed scoring
on the grammar used by either Rust decoder.

```rust,ignore
use burn_gguf::model::cohere::schema::{
    RustGrammar, RustSemantics, semantic::{Catalog, Symbol, Type},
};

let mut api = Catalog::closed();
api.insert(Symbol::new("crate", "PORT"), Type::Named("u32".into()));
api.insert(Symbol::new("crate", "ENABLED"), Type::Named("bool".into()));
let grammar = RustGrammar::new(&tokenizer)?
    .with_semantics(RustSemantics::Cuda)
    .with_crate_constants(&api)?;
```

The provider must enumerate the complete `crate` namespace. Rebuild the
grammar when it changes. The host indexes possible next token IDs by path
prefix and expected primitive type. Unknown constant types remain eligible.
At a recognized token boundary in `let enabled: bool = crate::`, the GPU
scores only continuations of `ENABLED;`.

DSpark plans a token subset for each speculative prefix, including the
bonus prediction. The first incompatible proposal becomes a correction
position. A CUDA graph runs the transformer at the chosen verification
width. Open positions share a dense head call and typed positions share
an indexed call over (position, token ID) pairs. Only accepted prefixes
advance the Rust cursor. Planning and indexed winner selection run on
the host. Use `RustSession::with_batched_references(false)` to pause
drafting and replay the scalar graph at typed positions instead.

`RustSession::projection` counts typed positions and rows scored, including
discarded speculation. The `mixed` and `multi` counts describe batches with
both open and typed positions and batches with multiple typed positions,
respectively. These counts can overlap. Excluded logits are unavailable during indexed
scoring, so only the dense benchmark can count rejected winners.

Recognized slots include explicitly typed simple let, const and static
initializers, direct returns in simple functions with primitive results,
and the final operand of simple boolean expressions such as
`let ok: bool = ready && crate::ENABLED;`. The selected path must end in
a semicolon. For external modules the full namespace and both colons must
already be present. For `crate` matching can start after the keyword.
Unrecognized prefixes or types without eligible candidates keep ordinary
decoding. A token spanning the whole reference can bypass the policy.
Always check the result with the compiler.

### Standard library and Cargo dependencies

`RustdocSymbols` reads selected modules from local rustdoc HTML. Use the
target toolchain's installed rust-docs and freshly generated dependency docs.
Prepare the inputs in the trusted project with the same target and feature
selection used for compilation. Cargo doc can execute build scripts.

```sh
rustc --print sysroot
cargo metadata --locked --format-version 1 > metadata.json
cargo doc --locked --package example --lib
```

For a workspace package named `example` with a dependency declared as
`search = { package = "memchr", version = "2" }`, the resolved Cargo name
is `search`. Pass the sysroot above and the directory containing the
dependency docs (usually `target/doc`).

```rust,ignore
use burn_gguf::model::cohere::schema::{RustGrammar, RustSemantics, RustdocSymbols};
use std::sync::Arc;

let metadata = serde_json::from_slice(&std::fs::read("metadata.json")?)?;
let mut api = RustdocSymbols::new(sysroot)
    .with_dependencies(&metadata, "example", doc_dir)?;
api.index_module("std::process")?;
api.index_module("std::f32::consts")?;
api.index_module("search")?;
let angles = api.constant_subset("std::f32::consts", &["PI", "TAU"])?;
let grammar = RustGrammar::new(&tokenizer)?
    .with_symbols(Arc::new(api))
    .with_semantics(RustSemantics::Cuda)
    .with_module_constants("std::f32::consts", &angles)?;
```

The incremental checker can reject `search::memchr(false, buf)` because
the first parameter is u8. Lookup covers fully qualified paths in indexed
modules of std, core, alloc and normal direct library dependencies. It
extracts primitive constants and simple free function signatures. Missing
pages, unsupported signatures and unrecognized types remain unknown.
HTML format changes, stale docs, platform differences, imports and local
module shadowing can affect results. There is no automatic resolution of
traits, generic substitutions or re-exports without their own declaration
pages.

The open index alone never restricts the vocabulary. The optional
`constant_subset` call deliberately limits this task to PI and TAU after
a compatible prefix such as `let angle: f32 = std::f32::consts::`.
Register additional namespaces with separate `with_module_constants`
calls. Build these snapshots before generation.

### Explicit Rust imports and module vocabularies

Both the incremental checker and DSpark prefix planner resolve completed
`use` and `pub use` statements in source order. They handle module renames,
explicit item imports, grouped paths and `self as`. A block can shadow an
alias. Closing the block restores the enclosing binding. A rejected candidate
does not publish its imports. Directly imported functions and constants use
the existing value stack when the provider knows their type.

To restrict a module to **all primitive constants found in its rustdoc
pages**, opt into `indexed_constants`. For instance, given a Cargo dependency
named `binary` whose package is `object`, configure the provider before
building the grammar.

```rust,ignore
api.index_module("binary::elf")?;
let elf = api.indexed_constants("binary::elf")?;
let grammar = RustGrammar::new(&tokenizer)?
    .with_symbols(Arc::new(api))
    .with_semantics(RustSemantics::Cuda)
    .with_module_constants("binary::elf", &elf)?;
```

In generated source, `use binary::elf as format;` makes a typed prefix
like `let kind: u16 = format::` eligible for indexed projection. Each
candidate must continue at least one compatible constant spelling. A
tokenizer piece can cover part of a name. Use this policy only where
excluding functions and undocumented or unsupported constants is intended.
The rustdoc index is partial. Rebuild it when the target or dependencies
change.

The planner requires a qualified module path for external pruning. Bare
imported names receive incremental checks. Glob imports, forward imports,
relative paths through parent modules and full Rust module visibility are
outside this subset. Type compatibility alone cannot determine which
same-typed constant the program needs.

### Rust trait checks and compiler retries

The semantic stack supports `Op::Require(TraitBound)` on the top value
and `Op::Compare` on a pair of operands. CPU and CUDA evaluate the same
rules. The Rust cursor checks simple named struct fields against derived
Copy, Eq, Ord and Hash obligations, checks comparison operands for
PartialEq compatibility, and allows a borrowed String where a function
expects `&str`. These rules reject known conflicts such as Copy on String
or Eq on f64. Unknown types remain eligible. Custom implementations,
generics and macro expansions still need the compiler.

With `north-rust`, use a RustSession with enough context for a retry
prompt containing the previous file plus the per-pass generation limit.
For a dependency renamed from object to binary, pass a compatible rlib
from the same toolchain and target as rustc on PATH.

```rust
let compiler = RustCompiler {
    libraries: vec![("object".into(), "binary".into(), object_rlib)],
};
let checked = session.generate_checked(task, &template, &tokenizer, &compiler, 4096, 3)?;
for pass in &checked.attempts {
    eprintln!("{:?} {:?}", pass.elapsed, pass.diagnostics);
}
```

Each completed file gets Rust 2024 metadata checks in binary and test
modes. A retry can recheck a local edit for a renamed dependency, Copy
derive or string assertion, generate a missing main, or regenerate the
file with diagnostics. Each new decode starts with fresh semantic state
and prompt prefill. Repeated rejected files and exhausted budgets return
errors. The retry count includes compiler-only edits.

This opt-in path neither links nor runs the generated binary or tests.
Use an isolated environment with resource limits for untrusted input.
The library does not sandbox rustc or enforce a compiler timeout. Macro
expansion can read files or execute procedural macros.

### Test-guided speculative retries

`RustdocSymbols::integer_value("binary::elf::SHT_PROGBITS")` returns
a normalized decimal string after indexing the module. Only documented
integer literals are supported. Missing values and expressions return
`None`. Generate the docs with the same dependency versions, features
and target as the supplied libraries.

Pass `Some(&mut guide)` as the last argument to
`RustSession::generate_tested` after the arguments to `generate_checked`.
The caller implements `RustTestGuide` and controls test isolation, feedback
and permitted edits.

* `failures` runs only after both compiler checks pass. Return an empty
  vector for success, failing test names for another attempt, or an
  error for infrastructure failures.
* `instructions` constructs a self-contained repair request. The engine
  adds the failing names. Supply only the relevant code and facts.
* `apply` validates the speculative Rust proposal and returns the updated
  file. Reject edits outside the intended scope. The engine rechecks the
  file and reruns the tests before accepting it.

Compiler and test feedback share the retry budget. Rejected proposals,
repeated files and runner errors stop generation. The default compiler
path never executes generated tests. The inventory benchmark uses an
opt-in Linux runner with Bubblewrap, GCC, prlimit and Python 3. It mounts
the toolchain and dependencies for compilation and runs executables in
fresh namespaces with time and resource limits. The initial rustc metadata
checks still run in the caller's environment. Isolate the entire process
when handling untrusted sources.

### Constraining calls to unfamiliar Rust functions

After indexing a dependency module with RustdocSymbols, opt into a closed
set of documented free functions returning primitive types.

```rust
docs.index_module("novel")?;
let functions = docs.indexed_functions("novel")?;
let grammar = RustGrammar::new(&tokenizer)?
    .with_semantics(RustSemantics::Cuda)
    .with_local_calls("novel", &functions)?
    .with_symbols(std::sync::Arc::new(docs));
```

Use `with_module_functions` instead of `with_local_calls` to leave
arguments open. Both restrict token choices after a recognized qualified
path such as `let a: u16 = novel::`. The expected result type selects a
set of function names through the opening parenthesis. Registering a
policy replaces the previous policy for that module.

The optional local argument policy handles a single straight-line
function with simple parameters and explicitly typed let statements.
For direct, fully qualified unary calls it restricts the argument to
visible bindings matching the primitive parameter type, ending with
`);`. This excludes literals and expressions. If scope analysis fails
or no matching binding exists, arguments stay open. The CPU prepares
the candidate list and the GPU projects only those rows. The caller must
still validate behavior, especially when several functions have the same
signature. Neither policy forces the model to introduce a typed binding.
