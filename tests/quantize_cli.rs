use burn_gguf::GgufLoader;
use gguf_rs::{
    GGMLType,
    writer::{GGUFWriter, TensorInfo},
};
use safetensors::tensor::{Dtype, TensorView, serialize};
use std::{fs, process::Command};

#[test]
fn quantize_writes_readable_north_gguf() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let template = root.join("template.gguf");
    let output = root.join("north.gguf");
    let tensors = [
        ("output_norm.weight", vec![32], GGMLType::F32),
        ("token_embd.weight", vec![32, 1], GGMLType::Q8_0),
        (
            "blk.0.ffn_gate_exps.weight",
            vec![256, 1, 1],
            GGMLType::Q2_K,
        ),
    ];
    let mut writer = GGUFWriter::new(&template, 3)?;
    writer.add_metadata("general.architecture", "cohere2moe");
    writer.add_metadata("tokenizer.chat_template", "old");
    for (name, shape, _) in &tensors {
        writer.add_tensor(TensorInfo {
            name: (*name).into(),
            shape: shape.clone(),
            dtype: GGMLType::F32 as u32,
        });
    }
    writer.write()?;
    for (i, (_, shape, _)) in tensors.iter().enumerate() {
        writer.write_tensor_data(i, &vec![0; 4 * shape.iter().product::<u64>() as usize])?;
    }
    writer.finalize()?;

    let floats = |len| {
        (0..len)
            .flat_map(|i| (if i % 2 == 0 { -1.0_f32 } else { 1.0_f32 }).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let norm = half::bf16::from_f32(1.0).to_le_bytes().repeat(32);
    let embedding = floats(32);
    let expert = floats(256);
    let inputs = [
        (
            "model.norm.weight",
            TensorView::new(Dtype::BF16, vec![32], &norm)?,
        ),
        (
            "model.embed_tokens.weight",
            TensorView::new(Dtype::F32, vec![1, 32], &embedding)?,
        ),
        (
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            TensorView::new(Dtype::F32, vec![1, 256], &expert)?,
        ),
    ];
    let weight_map = inputs
        .iter()
        .map(|(name, _)| (*name, "model.safetensors"))
        .collect::<std::collections::BTreeMap<_, _>>();
    fs::write(
        root.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({"weight_map": weight_map}))?,
    )?;
    fs::write(root.join("model.safetensors"), serialize(inputs, None)?)?;
    fs::write(root.join("chat_template.jinja"), "{{ messages }}")?;

    let result = Command::new(env!("CARGO_BIN_EXE_quantize"))
        .arg(root)
        .arg("--metadata")
        .arg(&template)
        .arg("--output")
        .arg(&output)
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let loader = GgufLoader::open(output.to_str().unwrap())?;
    let model = loader.model();
    assert_eq!(model.model_family(), "cohere2moe");
    assert_eq!(
        model
            .metadata()
            .get("tokenizer.chat_template")
            .and_then(|value| value.as_str()),
        Some("{{ messages }}")
    );
    assert_eq!(model.tensors().len(), tensors.len());
    for (name, shape, kind) in tensors {
        let tensor = loader.tensor_info(name)?;
        assert_eq!(tensor.shape, shape);
        assert_eq!(tensor.kind, kind as u32);
        assert_eq!(tensor.offset % 32, 0);
    }
    let q2 = loader
        .tensor("blk.0.ffn_gate_exps.weight")?
        .try_to_vec::<f32>()?;
    assert!(q2.iter().enumerate().all(|(i, &value)| {
        let expected = if i % 2 == 0 { -1.0 } else { 1.0 };
        (value - expected).abs() < 0.01
    }));
    let q8 = loader.packed_tensor_bytes("token_embd.weight")?;
    assert_eq!(
        q8,
        &[
            half::f16::from_f32(1.0 / 127.0).to_le_bytes().as_slice(),
            &[129, 127].repeat(16)
        ]
        .concat()
    );
    assert_eq!(
        loader.tensor("output_norm.weight")?.try_to_vec::<f32>()?,
        vec![1.0; 32]
    );
    Ok(())
}
