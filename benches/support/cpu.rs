use burn_gguf::GgufLoader;
use criterion::{Criterion, Throughput};
use gguf_rs::writer::{GGUFWriter, TensorInfo};
use std::{
    hint::black_box,
    path::{Path, PathBuf},
};

pub(super) fn fixture() -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("synthetic.gguf");
    let mut writer = GGUFWriter::new(&path, 3).unwrap();
    writer.add_metadata("general.architecture", "test");
    // Put the measured Q4 payload before the final mmap page.
    for (name, dtype) in [("q4_0", 2), ("f32", 0)] {
        writer.add_tensor(TensorInfo {
            name: name.into(),
            shape: vec![512, 512],
            dtype,
        });
    }
    writer.write().unwrap();
    let f32s: Vec<u8> = (0..512 * 512)
        .flat_map(|i| ((i % 101) as f32 / 101.).to_le_bytes())
        .collect();
    let q4: Vec<u8> = (0..512 * 512 / 32)
        .flat_map(|i| {
            let mut bytes = [0u8; 18];
            bytes[..2].copy_from_slice(&half::f16::from_f32(0.0625).to_le_bytes());
            for (j, byte) in bytes[2..].iter_mut().enumerate() {
                *byte = (i * 13 + j * 7) as u8;
            }
            bytes
        })
        .collect();
    writer.write_tensor_data(0, &q4).unwrap();
    writer.write_tensor_data(1, &f32s).unwrap();
    writer.finalize().unwrap();
    (dir, path.to_str().unwrap().into())
}

pub(super) fn cpu(c: &mut Criterion, path: &str, tokenizer_path: &Path) {
    let tok = || tokenizers::Tokenizer::from_file(tokenizer_path).unwrap();
    c.bench_function("cpu/tokenizer_parse", |b| b.iter(|| black_box(tok())));
    c.bench_function("cpu/gguf_and_tokenizer_setup", |b| {
        b.iter(|| black_box((GgufLoader::open(path).unwrap(), tok())))
    });
    c.bench_function("cpu/gguf_index", |b| {
        b.iter(|| black_box(GgufLoader::open(path).unwrap()))
    });
    let loader = GgufLoader::open(path).unwrap();
    let mut group = c.benchmark_group("cpu/decode_tensor");
    group.throughput(Throughput::Elements(512 * 512));
    for name in ["f32", "q4_0"] {
        group.bench_function(name, |b| b.iter(|| black_box(loader.tensor(name).unwrap())));
    }
    group.finish();
}

pub(super) fn tokenizer(dir: &Path) -> PathBuf {
    let tokenizer_path = dir.join("tokenizer.json");
    let mut trainer = tokenizers::models::TrainerWrapper::BpeTrainer(
        tokenizers::models::bpe::BpeTrainerBuilder::new()
            .show_progress(false)
            .vocab_size(512)
            .build(),
    );
    let mut tokenizer = tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default());
    tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace {}));
    tokenizer
        .train(
            &mut trainer,
            (0..1000).map(|i| {
                format!("Token {i}: pack mixed GGUF bytes for prompt and completion {i:x}")
            }),
        )
        .unwrap();
    tokenizer.save(&tokenizer_path, false).unwrap();
    tokenizer_path
}
