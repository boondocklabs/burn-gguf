# Conversion profiles

Run `quantize --list-profiles` to list built-in names. The converter matches
the `detect` tensor against the checkpoint index. If multiple profiles match,
select one with `--profile NAME`. A JSON path loads an edited profile directly.

| Profile | Inputs alongside weights | GGUF output |
| --- | --- | --- |
| [transcribe-2-nano](transcribe-2-nano.json) | `tokenizer.json` and `alignment_tokenizer/tokenizer.json` | Q8_0 CTC and encoder projections, pointwise convolutions and tied embedding. FP32 audio features, spatial and depthwise convolutions, biases and normalization. |
| [north-mini-code](north-mini-code.json) | `chat_template.jinja` | Q2_K expert stacks, Q8_0 dense matrices and FP32 routers and norms. Supply the matching `tokenizer.json` separately for chat. |
| [north-mini-code-dspark](north-mini-code-dspark.json) | `config.json` | Q8_0 companion matrices, FP32 norms and biases, and exact I64 `d2t` offsets. Uses the North target's embedding and tokenizer. |

North Mini Code uses the [published limits](https://huggingface.co/CohereLabs/North-Mini-Code-1.0)
of 256,000 tokens for the full context and 64,000 for output. The checkpoint's
`max_position_embeddings` value of 500,000 exceeds the supported context. The profile records
the output limit in the custom `cohere2moe.max_output_tokens` field. Consumers
must enforce this limit separately. The DSpark companion keeps its own 65,536
token window.

## Editing a profile

Use `quantize CHECKPOINT --profile transcribe-2-nano --matrix BF16 -o nano.gguf`
to preserve BF16 matrix bytes. FP16 and FP32 inputs are rounded to BF16.
The override affects ordinary matrices only. Expert stacks and the profile's
FP32 exceptions keep their existing formats.

- `detect` names a required source tensor. `required_shapes` checks source
  dimensions in safetensors order before writing the output.
- `layout` is either `identity` to keep source names or `north` to rename
  layers and stack numbered experts in ascending order.
- `matrix` and the North-only `experts` accept `BF16`, `Q8_0`, `Q4_0`, `Q4_K` and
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
