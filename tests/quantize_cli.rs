use burn_gguf::GgufLoader;
use gguf_rs::GGMLType;
use safetensors::tensor::{Dtype, TensorView, serialize};
use std::{fs, process::Command};

#[test]
fn quantize_writes_readable_north_gguf() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let output = root.join("north.gguf");
    let tensors = [
        ("output_norm.weight", vec![2048], GGMLType::F32),
        ("token_embd.weight", vec![32, 1], GGMLType::Q8_0),
        (
            "blk.1.ffn_gate_exps.weight",
            vec![256, 1, 128],
            GGMLType::Q2_K,
        ),
    ];
    let floats = |len| {
        (0..len)
            .flat_map(|i| (if i % 2 == 0 { -1.0_f32 } else { 1.0_f32 }).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let norm = half::bf16::from_f32(1.0).to_le_bytes().repeat(2048);
    let embedding = floats(32);
    let expert = floats(256);
    let mut inputs = vec![
        (
            "model.norm.weight".to_owned(),
            TensorView::new(Dtype::BF16, vec![2048], &norm)?,
        ),
        (
            "model.embed_tokens.weight".to_owned(),
            TensorView::new(Dtype::F32, vec![1, 32], &embedding)?,
        ),
    ];
    for i in 0..128 {
        inputs.push((
            format!("model.layers.1.mlp.experts.{i}.gate_proj.weight"),
            TensorView::new(Dtype::F32, vec![1, 256], &expert)?,
        ));
    }
    let weight_map = inputs
        .iter()
        .map(|(name, _)| (name, "model.safetensors"))
        .collect::<std::collections::BTreeMap<_, _>>();
    fs::write(
        root.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({"weight_map": weight_map}))?,
    )?;
    fs::write(root.join("model.safetensors"), serialize(inputs, None)?)?;
    fs::write(root.join("chat_template.jinja"), "{{ messages }}")?;

    let result = Command::new(env!("CARGO_BIN_EXE_quantize"))
        .arg(root)
        .arg("--output")
        .arg(&output)
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let loader = GgufLoader::open(output.to_str().unwrap())?;
    burn_gguf::model::cohere::NorthConfig::from_gguf(&loader)?;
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
        .tensor("blk.1.ffn_gate_exps.weight")?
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
        vec![1.0; 2048]
    );
    Ok(())
}

#[test]
fn nano_profiles_and_single_file_conversion() -> anyhow::Result<()> {
    let bin = env!("CARGO_BIN_EXE_quantize");
    let list = Command::new(bin).arg("--list-profiles").output()?;
    assert!(list.status.success());
    let names = String::from_utf8(list.stdout)?;
    assert!(names.lines().any(|s| s == "north-mini-code"));
    assert!(names.lines().any(|s| s == "transcribe-2-nano"));
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let matrix = "transf_decoder._decoder.encoder_bridge.weight";
    let point = "encoder.layers.0.conv.pointwise_conv1.weight";
    let data = 1f32.to_le_bytes().repeat(256);
    let norm = vec![0; 4096];
    let mut ctc = vec![0u8; 14965 * 768 * 2];
    ctc[..2].copy_from_slice(&half::bf16::from_f32(-1.25).to_le_bytes());
    let inputs = [
        (
            "encoder.final_norm.weight",
            TensorView::new(Dtype::F32, vec![768], &norm[..3072])?,
        ),
        (
            "transf_decoder._decoder.final_norm.weight",
            TensorView::new(Dtype::F32, vec![1024], &norm)?,
        ),
        (matrix, TensorView::new(Dtype::F32, vec![1, 256], &data)?),
        (point, TensorView::new(Dtype::F32, vec![1, 256, 1], &data)?),
        (
            "aux_ctc.heads.8.net.1.weight",
            TensorView::new(Dtype::BF16, vec![14965, 768, 1], &ctc)?,
        ),
        (
            "aux_ctc.boundary_head.out.weight",
            TensorView::new(Dtype::F32, vec![2, 256, 1], &norm[..2048])?,
        ),
        (
            "aux_ctc.boundary_head.sub",
            TensorView::new(Dtype::F32, vec![8, 256], &ctc[..8192])?,
        ),
        (
            "conv.num_batches_tracked",
            TensorView::new(Dtype::I64, vec![], &[0; 8])?,
        ),
    ];
    fs::write(root.join("model.safetensors"), serialize(inputs, None)?)?;
    fs::write(root.join("tokenizer.json"), "{}")?;
    fs::create_dir(root.join("alignment_tokenizer"))?;
    fs::write(root.join("alignment_tokenizer/tokenizer.json"), "alignment")?;
    let mut profile: serde_json::Value =
        serde_json::from_str(include_str!("../profiles/transcribe-2-nano.json"))?;
    profile["matrix"] = "Q4_K".into();
    profile["metadata"]["general.name"] = "custom".into();
    fs::write(root.join("custom.json"), serde_json::to_vec(&profile)?)?;
    profile["matrix"] = "BF16".into();
    fs::write(root.join("bf16.json"), serde_json::to_vec(&profile)?)?;
    for (id, kind) in [
        ("", GGMLType::Q8_0),
        ("transcribe-2-nano", GGMLType::Q8_0),
        ("custom.json", GGMLType::Q4_K),
        ("bf16.json", GGMLType::BF16),
        ("override", GGMLType::BF16),
    ] {
        let output = root.join(format!("{id}.gguf"));
        let mut cmd = Command::new(bin);
        cmd.current_dir(root).arg(root).arg("-o").arg(&output);
        if id == "override" {
            cmd.args(["--profile", "transcribe-2-nano", "--matrix", "BF16"]);
        } else if !id.is_empty() {
            cmd.arg("--profile").arg(id);
        }
        let result = cmd.output()?;
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let loader = GgufLoader::open(output.to_str().unwrap())?;
        assert_eq!(loader.model().model_family(), "cohere_asr_v2");
        assert_eq!(loader.model().tensors().len(), 7);
        if matches!(kind, GGMLType::BF16) {
            assert_eq!(loader.model().metadata()["general.file_type"], 32);
            assert_eq!(
                loader.packed_tensor_bytes("aux_ctc.heads.8.net.1.weight")?,
                ctc
            );
            assert_eq!(
                loader.packed_tensor_bytes(matrix)?,
                half::bf16::from_f32(1.).to_le_bytes().repeat(256)
            );
        }
        let ctc = loader.tensor_info("aux_ctc.heads.8.net.1.weight")?;
        assert_eq!(ctc.shape, [768, 14965]);
        let dtype = kind as u32;
        assert_eq!(ctc.kind, dtype);
        for name in [
            "aux_ctc.boundary_head.out.weight",
            "aux_ctc.boundary_head.sub",
        ] {
            assert_eq!(loader.tensor_info(name)?.kind, GGMLType::F32 as u32);
        }
        let meta = loader.model().metadata();
        assert_eq!(
            meta.get("tokenizer.huggingface.json").unwrap().as_str(),
            Some("{}")
        );
        assert_eq!(
            meta.get("tokenizer.alignment.json").unwrap().as_str(),
            Some("alignment")
        );
        if id == "custom.json" {
            assert_eq!(meta.get("general.name").unwrap().as_str(), Some("custom"));
        }
        for name in [matrix, point] {
            let info = loader.tensor_info(name)?;
            assert_eq!(info.kind, dtype);
            assert_eq!(info.shape, [256, 1]);
        }
        assert!(!cmd.output()?.status.success());
    }
    for file in [
        "../tokenizer.json",
        "/tokenizer.json",
        "foo/../../tokenizer.json",
    ] {
        let mut invalid = profile.clone();
        invalid["files"]["tokenizer.alignment.json"] = file.into();
        let path = root.join("invalid.json");
        fs::write(&path, serde_json::to_vec(&invalid)?)?;
        let result = Command::new(bin)
            .arg(root)
            .arg("--profile")
            .arg(path)
            .arg("-o")
            .arg(root.join("invalid.gguf"))
            .output()?;
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("relative checkpoint asset path"));
    }
    profile["required_shapes"]["encoder.final_norm.weight"] = serde_json::json!([1536]);
    fs::write(root.join("bad.json"), serde_json::to_vec(&profile)?)?;
    let bad = root.join("bad.gguf");
    let result = Command::new(bin)
        .arg(root)
        .arg("--profile")
        .arg(root.join("bad.json"))
        .arg("-o")
        .arg(&bad)
        .output()?;
    assert!(!result.status.success());
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("incompatible encoder.final_norm.weight")
    );
    assert!(!bad.exists());
    Ok(())
}

#[test]
fn dspark_preserves_token_offsets_and_config() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let config = r#"{"model_type":"cohere_dspark","target_layer_ids":[2,13,24,35,46]}"#;
    fs::write(root.join("config.json"), config)?;
    let offsets = [1i64, -1]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect::<Vec<_>>()
        .repeat(16000);
    let norm = half::bf16::ONE.to_le_bytes().repeat(2048);
    let matrix = vec![0; 768 * 2560 * 2];
    let inputs = [
        ("d2t", TensorView::new(Dtype::I64, vec![32000], &offsets)?),
        (
            "norm.weight",
            TensorView::new(Dtype::BF16, vec![2048], &norm)?,
        ),
        (
            "markov_head.joint_proj.weight",
            TensorView::new(Dtype::BF16, vec![768, 2560], &matrix)?,
        ),
    ];
    fs::write(root.join("model.safetensors"), serialize(inputs, None)?)?;
    let output = root.join("draft.gguf");
    let run = Command::new(env!("CARGO_BIN_EXE_quantize"))
        .arg(root)
        .arg("-o")
        .arg(&output)
        .output()?;
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let loader = GgufLoader::open(output.to_str().unwrap())?;
    assert_eq!(loader.model().model_family(), "cohere_dspark");
    assert_eq!(
        loader
            .model()
            .metadata()
            .get("cohere_dspark.config")
            .and_then(|v| v.as_str()),
        Some(config)
    );
    assert_eq!(loader.tensor_info("d2t")?.kind, GGMLType::I64 as u32);
    assert_eq!(loader.packed_tensor_bytes("d2t")?, offsets);
    assert_eq!(
        loader.tensor_info("norm.weight")?.kind,
        GGMLType::F32 as u32
    );
    let joint = loader.tensor_info("markov_head.joint_proj.weight")?;
    assert_eq!(joint.kind, GGMLType::Q8_0 as u32);
    assert_eq!(joint.shape, [2560, 768]);
    Ok(())
}

#[test]
fn qwen4_keeps_fused_experts_and_integer_lookup_metadata() -> anyhow::Result<()> {
    use burn_gguf::{ChatMessage, GenerationOptions, model::chat_template::ChatTemplate};
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut profile: serde_json::Value =
        serde_json::from_str(include_str!("../profiles/qwen4-35b-a3b.json"))?;
    // Exercise the production conversion with small stacks instead of 35B weights.
    profile["required_shapes"] = serde_json::json!({});
    let profile_path = root.join("small.json");
    fs::write(&profile_path, serde_json::to_vec(&profile)?)?;
    fs::write(root.join("config.json"), "{}")?;
    let table = profile["detect"].as_str().unwrap();
    let multipliers = profile["i64_tensors"][0].as_str().unwrap();
    let experts = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    let values = half::bf16::from_f32(1.0).to_le_bytes().repeat(2 * 4 * 32);
    let ints = i64::MAX.to_le_bytes().repeat(3);
    let inputs = [
        (table, TensorView::new(Dtype::BF16, vec![2, 128], &values)?),
        (
            experts,
            TensorView::new(Dtype::BF16, vec![2, 4, 32], &values)?,
        ),
        (multipliers, TensorView::new(Dtype::I64, vec![3], &ints)?),
        (
            "model.visual.x",
            TensorView::new(Dtype::I64, vec![3], &ints)?,
        ),
        ("mtp.x", TensorView::new(Dtype::I64, vec![3], &ints)?),
    ];
    fs::write(root.join("model.safetensors"), serialize(inputs, None)?)?;
    let output = root.join("qwen4.gguf");
    let result = Command::new(env!("CARGO_BIN_EXE_quantize"))
        .arg(root)
        .arg("--profile")
        .arg(profile_path)
        .arg("-o")
        .arg(&output)
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let loader = GgufLoader::open(output.to_str().unwrap())?;
    assert_eq!(loader.model().tensors().len(), 3);
    assert_eq!(loader.tensor_info(experts)?.shape, [32, 4, 2]);
    assert_eq!(loader.tensor_info(experts)?.kind, GGMLType::Q4_0 as u32);
    assert_eq!(loader.tensor_info(table)?.kind, GGMLType::Q8_0 as u32);
    assert_eq!(loader.packed_tensor_bytes(multipliers)?, ints);
    let template = ChatTemplate::from_gguf(&loader)?;
    let history = [ChatMessage {
        assistant: false,
        text: "Hello".into(),
        reasoning: String::new(),
    }];
    for thinking in [false, true] {
        let prompt = template.render(
            &history,
            "",
            GenerationOptions {
                thinking: Some(thinking),
                ..Default::default()
            },
        )?;
        let effort = if thinking { "high" } else { "off" };
        let close = if thinking { "" } else { "</think>" };
        assert_eq!(
            prompt,
            format!(
                "<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>{close}"
            )
        );
    }
    Ok(())
}
