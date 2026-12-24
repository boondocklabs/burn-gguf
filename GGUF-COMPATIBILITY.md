# GGUF compatibility

North Mini Code uses the `cohere2moe` architecture. The Q4_K_M checkpoint is the
reference for CUDA inference and LoRA training. Chat reads the checkpoint's
chat template and uses a matching `tokenizer.json`.

The text loader also recognizes `llama`, `qwen3`, `qwen35`, and `qwen4`. Device and
quantization support vary by architecture. Qwen3.5 uses CUDA. LoRA training
supports the `cohere2moe` and `qwen2` architectures on CUDA.

For `qwen4`, use the [Qwen4-35B-A3B profile](profiles/qwen4-35b-a3b.json).
This burn-gguf layout uses the original text tensor names, fused gate/up
expert stacks, a JSON configuration and host-resident Q8_0 n-gram tables.
It requires a matching external tokenizer and supports text generation only.

Training freezes the base checkpoint and optimizes adapter factors. The
trainer writes a separate GGUF adapter. The original weights remain available
for loading another session or adapter.

The optional `speech` feature loads `cohere_asr_v2` files produced by the
[Transcribe 2 Nano profile](profiles/transcribe-2-nano.json). These use the
original checkpoint tensor names, flattened pointwise convolutions and an
embedded Hugging Face tokenizer. Use `TranscribeNano::from_gguf` for speech.
