# GGUF compatibility

North Mini Code uses the `cohere2moe` architecture. The Q4_K_M checkpoint is the
reference for CUDA inference and LoRA training. Chat reads the checkpoint's
chat template and uses a matching `tokenizer.json`.

The text loader also recognizes `llama`, `qwen3`, and `qwen35`. Device and
quantization support vary by architecture. Qwen3.5 uses CUDA. LoRA training
supports the `cohere2moe` and `qwen2` architectures on CUDA.

Training freezes the base checkpoint and optimizes adapter factors. The
trainer writes a separate GGUF adapter. The original weights remain available
for loading another session or adapter.

The optional `speech` feature loads `cohere_asr_v2` files produced by the
[Transcribe 2 Nano profile](profiles/transcribe-2-nano.json). These use the
original checkpoint tensor names, flattened pointwise convolutions and an
embedded Hugging Face tokenizer. Use `TranscribeNano::from_gguf` for speech.
