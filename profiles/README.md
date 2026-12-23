# Conversion profiles

Run `quantize --list-profiles` to list built-in names. The converter matches
the `detect` tensor against the checkpoint index. If multiple profiles match,
select one with `--profile NAME`. A JSON path loads an edited profile directly.

| Profile | Inputs alongside weights | GGUF output |
| --- | --- | --- |
| [transcribe-2-nano](transcribe-2-nano.json) | `tokenizer.json` and `alignment_tokenizer/tokenizer.json` | Q8_0 CTC and encoder projections, pointwise convolutions and tied embedding. FP32 audio features, spatial and depthwise convolutions, biases and normalization. |
| [qwen4-35b-a3b](qwen4-35b-a3b.json) | `config.json` | Text decoder with Q4_0 fused expert stacks, Q8_0 matrices and host n-gram tables, FP32 norms and convolutions, and exact I64 lookup parameters. |
| [north-mini-code](north-mini-code.json) | `chat_template.jinja` | Q2_K expert stacks, Q8_0 dense matrices and FP32 routers and norms. Supply the matching `tokenizer.json` separately for chat. |
| [north-mini-code-dspark](north-mini-code-dspark.json) | `config.json` | Q8_0 companion matrices, FP32 norms and biases, and exact I64 `d2t` offsets. Uses the North target's embedding and tokenizer. |

## Editing a profile

Use `quantize CHECKPOINT --profile transcribe-2-nano --matrix BF16 -o nano.gguf`
to preserve BF16 matrix bytes. FP16 and FP32 inputs are rounded to BF16.
The override affects ordinary matrices only. Expert stacks and the profile's
FP32 exceptions keep their existing formats.

- `detect` names a required source tensor. `required_shapes` checks source
  dimensions in safetensors order before writing the output.
- `layout` is `identity` to keep source names or `north` to rename
  layers and stack numbered experts in ascending order. The `qwen4` layout keeps
  source names and fused rank-three expert stacks. Its n-gram tables stay Q8_0
  even with a matrix override.
- `matrix` and the North and Qwen4 `experts` field accept `BF16`, `Q8_0`, `Q4_0`, `Q4_K` and
  `Q2_K`. Rows must be divisible by 32 for Q8_0 and Q4_0, or 256 for K
  formats. Unaligned ordinary matrices stay FP32. Unaligned experts fail.
- `skip_prefixes` and `skip_suffixes` omit source tensors. Nano retains both
  alignment heads and skips training counters. `flatten_suffixes` converts matching
  source shapes from [out, in, 1] to [out, in]. `float_suffixes` keeps matching
  output matrices in FP32.
- `i64_tensors` lists exact output names to copy as signed 64-bit integers.
- `metadata` maps GGUF keys to strings, unsigned 32-bit integers, 32-bit floats
  (write a decimal point or exponent), booleans or boolean arrays. `files`
  maps keys to relative UTF-8 file paths inside the checkpoint directory. The
  converter sets the file type, quantizer and quantization version.

For example, copy the Nano profile, change `"matrix": "Q8_0"` to
`"matrix": "Q4_K"`, then run
`quantize /path/to/nano --profile ./custom.json -o nano-q4.gguf`.
