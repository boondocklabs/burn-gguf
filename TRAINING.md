# Train a LoRA adapter

`gguf-train` reads supervised JSONL with a `prompt` and `completion` on each
line. This CUDA example uses the [sample dataset](examples/data/north-code-sample.jsonl).
Run it from the repository root.

```sh
cargo run --locked --release --features gguf-train --bin gguf-train -- \
  --model /path/to/North-Mini-Code-1.0-UD-Q4_K_M.gguf --tokenizer /path/to/tokenizer.json \
  --data examples/data/north-code-sample.jsonl --output ./north-run \
  --rank 8 --last-blocks 1 --steps 4 --max-seq-len 64
```

This writes `north-run/adapter.gguf`. To reload it through the library,
initialize the same base checkpoint and LoRA layout, then call `load_adapter`
on the [LoRA model](src/model/training.rs). The
[`north_lora` example](examples/north_lora.rs) shows the load-and-generate flow.
