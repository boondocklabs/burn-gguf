# Stack-based semantic constraints in the DAG engine

## Available now

The [semantic module](../src/model/cohere/schema/semantic.rs) is part of
`north-facet`. Its CPU interpreter specializes a finite graph against one
provider snapshot. CUDA executes the resulting token DAG through the existing
indexed projection and replay kernels. [Integration example](../INTEGRATION.md#semantic-token-dags).

`SemanticDag::new` accepts arbitrary acyclic adjacency lists of annotated
`Edge` values. Node zero is the root. Each edge consumes one model token and
runs its program in order. The `Builder` helper joins tokenized fragments
and implements prefix sharing within each choice. Include a delimiter when
one token sequence would otherwise be a prefix of another. A fragment's
program runs on its final token. Adapters supply the names and event ordering.

The supported [instructions](../src/model/cohere/schema/semantic/machine.rs)
are `EnterScope`, `LeaveScope`, `Push`, `Bind`, `Resolve`, `Member`, `Expect`,
`Check`, `EndExpect`, `BeginCall`, `Argument` and `EndCall`. Stack depth
must agree at joins. The root starts empty, including the lexical scope
stack. Leaves must balance all four stacks. Bindings consume a value type.
Resolution pushes a type. A member replaces the receiver type. A check
consumes the value and keeps the expectation. A call consumes its callee,
checks each positional argument and pushes the result at a valid arity.
The type model uses exact nominal names, structural function signatures and
an unknown wildcard. Supply unknowns for semantics outside this model.

`bind` uses copy-on-write stacks and memoizes each distinct pair of node and
environment. External lookups are cached per symbol for this bind. A failed
check drops the entire edge trial. Backward pruning removes paths with no
legal completion. Equivalent surviving suffixes merge before upload. No
symbol service or interpreter is needed during replay. A provider edit
requires a new bind and a new device session. Rebuild enumerated choices
when their name sets change. Reuse the resulting graph across prompts only
when their initial environment is identical.

Distinct histories can expand exponentially. `Budget` defaults to 65,536
states and 1,000,000 edge trials. A build exceeding either bound returns an
error. These bounds do not cap total bytes or provider cost.

The [CUDA interpreter](../src/model/cohere/schema/semantic/device.rs)
also executes individual transactions on live stacks. The
[incremental Rust adapter](../src/model/cohere/schema/graph/rust/semantics.rs)
feeds the same instructions to either the CPU or CUDA interpreter for
selected Rust constructs. See [usage and limits](../INTEGRATION.md#incremental-rust-semantics).

## Design and extensions

The remainder describes the design, including future work on
grammar frontends, richer typing and broader Rust coverage. The API
sketches and instruction names below are illustrative.

## The central invariant

A syntax node identifies possible continuations. The complete decoding state
is a pair of a syntax position and a semantic environment. Never attach mutable
bindings to a shared node. Consider a finite grammar for this pseudocode.

```text
              bind x : Int
             /            \
enter scope                 reference <Int>  -> leave scope -> accept
             \            /
              bind y : Int
```

Both paths reach the same reference node. Only the first permits `x`, only
the second permits `y`, assuming these are the only visible names. The static
graph stays shared. Cache candidate sets by the full state, including the
project snapshot and any unfinished token, never by syntax node alone.
This diamond is the first regression test.

## Stack machine

Use immutable frames in a request-local arena. Copying a cursor copies handles.
A push allocates a frame pointing to its parent. A pop restores the parent.
A definition creates a new version of the current scope with the binding added.
It retains the same enclosing scope. Popping the scope removes every local
definition at once. Use small binding deltas first, then index hot scopes if
lookup cost warrants it.

```rust
struct Cursor {
    node: NodeId,
    env: EnvId,
}

struct Environment {
    scope: ScopeId,
    values: ValueStackId,
    expectations: ExpectationStackId,
    facts: TypeFactsId,
    partial: PartialTokenId,
}
```

| Storage | What lives there | Why it is separate |
|---|---|---|
| Scope stack | Parent frame, namespace, bindings, pending declarations | Nested blocks and shadowing |
| Value stack | Captured names, resolved symbols, inferred expression types | A completed expression can produce a value for its parent |
| Expectation stack | Required result type, callee, argument position, permitted symbol kinds | Argument and result constraints can change inside one lexical scope |
| Shared arenas | Interned names, symbol IDs, type terms, signatures, project facts | Multiple scopes and paths can reference the same declaration |
| Versioned facts | Type substitutions, unresolved obligations, lookup completeness | Sibling paths must never inherit speculative mutations |
| Partial token state | Unfinished bytes, identifier trie position, provisional lexer state | One model token may split a name or consume multiple grammar events |

Scope pop restores lexical visibility. It must not silently erase expression
results or constraints on outer variables. Rollback restores the entire
environment handle. Keep type substitutions persistent or use a reversible
log with a distinct checkpoint per live path. Reclaim unreachable trials at
safe boundaries. Scope depth, arena bytes and instructions per token have
explicit limits. Report exhaustion separately from a grammar contradiction.

## Semantic instructions

Give each syntax edge an optional program ID in a side table. Empty programs
use the existing fast path. Programs are short, typed and loop-free. Validate
operand kinds, stack effects, referenced IDs, branch joins and terminal stack
balance while compiling the graph. Guard underflow and capacity at runtime.
Stack shapes at a join must satisfy the destination contract. Contents may
differ. Do not introduce token-free cycles.

| Operation | Effect |
|---|---|
| `EnterScope(kind)`, `LeaveScope` | Push or restore lexical visibility |
| `BeginName(role)`, `AppendBytes(range)`, `EndName` | Assemble a spelling across token boundaries |
| `Declare(namespace)`, `Bind(type)` | Stage a declaration, then expose it at the language-defined boundary |
| `Resolve(namespace, kind)` | Look up a reference from the innermost scope outward |
| `Expect(type)`, `EndExpect` | Push or restore the required type |
| `PushType(type)`, `CheckAssignable` | Record an expression result and test compatibility under adapter rules |
| `BeginCall`, `NextArg`, `EndCall` | Track parameters, validate a completed call and return its result type |
| `CheckField`, `Finish` | Check a known member or validate outstanding obligations at a leaf |

Start with scope, declaration, lookup and exact type checks. Add calls and
members after proving the core. For example, with an outer `x: Int` and an
inner `x: Bool`, resolve the inner binding first. An integer expectation
cannot make the hidden outer binding visible. After `LeaveScope`, the same
reference resolves to the outer integer again.

## Construction and execution

1. Extract a backend-independent adjacency plan from
   `src/model/cohere/schema/graph/dag.rs`. Preserve `SyntaxDag::new` and
   `from_schema` as zero-program constructors. Add an annotated builder with
   stable edge IDs, a program pool and optional initial symbols. Sort an edge
   together with its program. Preserve destination identity through terminal
   actions before converting a leaf to the current GPU sentinel.
2. Provide a reference interpreter with `trial(cursor, edge)`,
   `candidates(cursor)`, `commit(trial)` and `finish(cursor)`. A trial executes
   the complete ordered byte and instruction sequence into a child environment.
   Its verdict is allowed, unknown or forbidden. Unknown remains eligible.
   Commit requires the same parent cursor and request revision. Rejected trials
   leave no visible changes. Only a proven contradiction excludes an edge.
3. Filter outgoing edges before projection. Keep token IDs, original edge slots
   and successor environments together. Zero legal edges means a dead end,
   not successful completion. One legal edge can advance without projection.
   For multiple choices project only surviving rows. Preserve deterministic
   ordering and tie breaking. A legal prefix need not have a valid completion.
   Start with explicit dead-end reporting. Bounded backtracking would require
   restoring model KV state as well as the semantic cursor.
4. Use the existing `DagSession` for ordinary greedy decoding. The CPU path
   computes the surviving row IDs into a stable device buffer and maps the
   winning slot back to its trial. Keep the current combined graph for
   unannotated regions. Static `Span::Forced`, `Span::Choices` and shortest
   paths describe syntax only. Stop at semantic boundaries or dry-run every
   action before batching. A forced token can still bind a symbol, pop a
   scope or fail a check. Run terminal actions even when KV writes are skipped.
5. Generalize frontends only after annotated DAGs work. The current Pest
   lowering to a regex loses capture boundaries. Preserve tagged events
   before automaton construction or accept explicit annotations from a
   builder. Distinct semantic event sequences cannot be merged just because
   their regex suffixes match. Reject ambiguous annotations initially.
   Lower Facet fields and Pest rules to the same event stream. Keep actions
   ordered by byte offset when one tokenizer piece crosses several boundaries.

### Closed and open candidate sets

A finite DAG already bounds the next IDs. Intersect them with semantic facts.
For a closed symbol slot, index visible spellings by a byte trie, filtered by
namespace, shadowing and compatible type. Keep partial names and legal
terminators. If both `x` and `xy` are valid, consuming `x` still permits either
a delimiter or `y`. A piece like `x);` must execute all following actions too.

An open language may have macros, imports or later declarations. Track
completeness per lookup domain, never infer it from the prompt. Hints may
guide search, but only exhaustive candidate sets can replace full projection.
The stack does not make the current finite DAG recursive. Open Rust can
supply a parser continuation as its syntax position, generating successors
lazily through the same transition API. Keep the packed acyclic backend for
finite schemas. A recursive grammar would need a separate return stack and
execution bounds.

## Accelerator path

Profile the CPU reference before adding kernels. First lower common checks
to compact operands and bitsets for symbol visibility, kinds and exact type
compatibility. Keep variable-size resolution and unknown cases on the host.
In `graph/dag/kernel.rs`, gather valid original edge slots, compact and pad
only with a valid slot, and publish an explicit empty-set flag. Check this flag
before any winner can commit. Use stable buffers and bucketed widths for CUDA
graph replay. Evaluate guards without mutating shared stacks. Apply effects
once for the winning edge. Compare GPU candidate sets, selected edges and
resulting environments against the CPU interpreter after each step.

Once ordinary decoding is correct, DSpark can use the same trial handles
for draft prefixes and promote only matching states. A mismatch resumes
from the last committed parent with the target correction. The verifier
and width scheduler must not own language semantics.

## Rust adapter

1. Keep the existing ByteLevel decoder and rust-analyzer parser in
   `src/model/cohere/schema/graph/rust.rs`. Build a syntax-event visitor over
   the parser output. Initially recompute facts at stable boundaries as a
   correctness reference. Introduce incremental checkpoints only after parity.
2. Record modules, functions, parameters, blocks, structs and named fields.
   Handle patterns, closure arguments and match arms as separate scope cases.
   Bind a local after its initializer. In `let n = n + 1;`, the right-hand
   `n` resolves to the previous binding. Distinguish value, type, macro and
   lifetime names. A brace in a literal or macro is not a lexical scope.
3. Seed explicit annotations and signatures. Propagate expected types through
   completed call arguments, record initializers and explicit returns. Begin
   with hints for mismatches. A partial expression may still add a conversion,
   operator or method call. Check arity only after a direct, fully resolved
   nonvariadic call closes.
4. Treat later item declarations, glob imports, macros, traits, autoderef,
   unsuffixed literals, coercions, generics and unresolved dependencies as
   sources of uncertainty. Never ban a bare name just because it is absent
   from a local table. Defer ownership, lifetimes and trait solving to compiler
   validation. Track unresolved uses for rechecking at item or file completion.

## Delivery and validation

| Milestone | Deliverable | Exit check |
|---|---|---|
| 1 | CPU annotated DAG builder, persistent stacks and interpreter | Diamond join, nested shadowing, delayed binding, type mismatch, rollback, empty set and terminal actions pass without a model |
| 2 | Serial North integration and dynamic candidate projection | Exact agreement with full masked logits, including ties, forced spans, truncation and reused sessions. Existing zero-program fixtures retain their IDs |
| 3 | Tagged grammar events, typed calls and member access | Alternate token splits produce equivalent environments. Test a small typed expression language and a record schema with cross-field references |
| 4 | Profile and lower frequent checks to CubeCL | CPU and CUDA agree after every edge, including invalid paths and capacity limits. Measure host sync, candidate counts, projected rows, memory and latency |
| 5 | Open Rust adapter and optional speculation | Replay valid compiler-checked fixtures with no false exclusions. Compare speculative IDs against serial semantic decoding across widths and rejected suffixes |

On `ryzen.local`, compare unannotated replay, full projection with reference
masking, CPU filtering plus indexed projection and GPU filtering. Use the
same weights and prompts. Include synthetic diamonds, many visible names,
deep nesting, typed expressions, closed records and open Wordlab. Report
cold capture and warm medians separately. Measure successful completions,
compiler diagnostics, false exclusions and time to a valid result alongside
tokens/s. The earlier Wordlab syntax screen saved only two of 2,129 target
rows. A rejection count alone cannot predict a speedup.
