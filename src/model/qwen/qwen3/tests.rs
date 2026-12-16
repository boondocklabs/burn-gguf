use super::*;
use crate::loader::tests::{f32_bytes, fixture};
use crate::model::decoder::DecoderModel;
use burn::tensor::TensorData;

#[test]
#[ignore = "requires Metal"]
fn qwen3_cache_growth_and_snapshot_metal() -> anyhow::Result<()> {
    let d = Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice);
    let cfg = Qwen3Config {
        hidden: 16,
        vocab: 32,
        layers: 2,
        intermediate: 24,
        heads: 4,
        kv_heads: 2,
        head_dim: 4,
        context: 192,
        epsilon: 1e-6,
        rope_base: 10000.,
        kv_f16: false,
    };
    let matrix = |name: String, input, output, seed| {
        let values = (0..input * output)
            .map(|i| ((i * 7 + seed) % 29) as f32 / 100. - 0.14)
            .collect::<Vec<_>>();
        (
            name,
            vec![input as u64, output as u64],
            0,
            f32_bytes(&values),
        )
    };
    let norm =
        |name: String, width: usize| (name, vec![width as u64], 0, f32_bytes(&vec![1.0; width]));
    let mut tensors = vec![
        matrix("token_embd.weight".into(), 16, 32, 1),
        matrix("output.weight".into(), 16, 32, 19),
        norm("output_norm.weight".into(), 16),
    ];
    for i in 0..2 {
        for (name, input, output, offset) in [
            ("attn_q", 16, 16, 2),
            ("attn_k", 16, 8, 3),
            ("attn_v", 16, 8, 4),
            ("attn_output", 16, 16, 5),
            ("ffn_gate", 16, 24, 6),
            ("ffn_up", 16, 24, 7),
            ("ffn_down", 24, 16, 8),
        ] {
            tensors.push(matrix(
                format!("blk.{i}.{name}.weight"),
                input,
                output,
                i + offset,
            ));
        }
        for (name, width) in [
            ("attn_norm", 16),
            ("ffn_norm", 16),
            ("attn_q_norm", 4),
            ("attn_k_norm", 4),
        ] {
            tensors.push(norm(format!("blk.{i}.{name}.weight"), width));
        }
    }
    let checkpoint = fixture(
        tensors
            .iter()
            .map(|(name, shape, dtype, bytes)| {
                (name.as_str(), shape.clone(), *dtype, bytes.clone())
            })
            .collect(),
    );
    let model = Qwen3::load(&checkpoint.loader, cfg, &d)?;
    let ids = (0..134).map(|i| i % 32).collect::<Vec<i32>>();
    let input = |ids: &[i32]| {
        Tensor::<2, Int>::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), &d)
    };
    let mut full = model.new_cache();
    let expected = model
        .forward_cached(input(&ids), &mut full)?
        .to_data()
        .try_to_vec::<f32>()?;
    assert_eq!(model.model_info().architecture, "qwen3");
    assert_eq!(model.model_info().vocab, 32);
    let mut session = model.decoder_session(d.clone(), ids.len());
    let mut independent = model.decoder_session(d.clone(), 1);
    assert!(session.decode(0).is_err());
    assert!(session.prefill(&[]).is_err());
    assert!(session.prefill(&[u32::MAX]).is_err());
    let prefix_ids = ids[..ids.len() - 1]
        .iter()
        .map(|&id| id as u32)
        .collect::<Vec<_>>();
    session.prefill_without_logits(&prefix_ids)?;
    let session_logits = session.decode(*ids.last().unwrap() as u32)?;
    assert_eq!(session_logits.len(), expected.len());
    for (a, b) in session_logits.iter().zip(&expected) {
        assert!((a - b).abs() < 1e-4, "session={a}, full={b}");
    }
    assert!(!session.supports_continuation());
    assert!(!session.rewind(1));
    assert!(session.prefill(&[0]).is_err());
    assert!(independent.decode(0).is_err());
    assert_eq!(independent.prefill(&[0])?.dims(), [1, 1, 32]);
    let mut prefix = model.new_cache();
    model.append(input(&ids[..127]), &mut prefix)?.to_data();
    assert_eq!(prefix.capacity(), 128);
    let before = prefix.layer_keys(0).clone().to_data().try_to_vec::<f32>()?;
    let mut branch = prefix.clone();
    let mut actual = Vec::new();
    for id in &ids[127..] {
        actual = model
            .forward_cached(input(&[*id]), &mut branch)?
            .to_data()
            .try_to_vec::<f32>()?;
    }
    assert_eq!(branch.capacity(), 192);
    assert_eq!(Qwen3::cache_position(&branch), 134);
    assert_eq!(prefix.position, 127);
    for (a, b) in actual.iter().zip(&expected) {
        assert!((a - b).abs() < 1e-4, "cached={a}, full={b}");
    }
    assert_eq!(
        before,
        prefix.layer_keys(0).clone().to_data().try_to_vec::<f32>()?
    );
    assert!(
        model
            .forward_cached(input(&vec![0; 60]), &mut branch)
            .is_err()
    );
    assert_eq!(branch.position, 134);
    Ok(())
}
#[test]
#[ignore = "requires Metal and QWEN3_GGUF"]
fn qwen3_prefill_matches_incremental_metal() -> anyhow::Result<()> {
    use cubecl::config::RuntimeConfig;
    let mut runtime = cubecl::config::CubeClRuntimeConfig::from_current_dir().override_from_env();
    runtime.compilation.cache = true;
    cubecl::config::CubeClRuntimeConfig::try_set(runtime);
    let l = GgufLoader::open(&std::env::var("QWEN3_GGUF")?)?;
    let mut cfg = Qwen3Config::from_gguf(&l)?;
    cfg.kv_f16 = false;
    let d = Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice);
    let mut model = Qwen3::load(&l, cfg, &d)?;
    let ids = [785i32, 6722, 315, 9822, 30, 198];
    for kv_f16 in [false, true] {
        model.cfg.kv_f16 = kv_f16;
        let mut whole = model.new_cache();
        let expected = model
            .forward_cached(
                Tensor::from_data(TensorData::new(ids.to_vec(), [1, ids.len()]), &d),
                &mut whole,
            )?
            .to_data()
            .try_to_vec::<f32>()?;
        let mut split = model.new_cache();
        let mut actual = Vec::new();
        for id in ids {
            actual = model
                .forward_cached(Tensor::from_data([[id]], &d), &mut split)?
                .to_data()
                .try_to_vec::<f32>()?;
        }
        let rmse = (actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
            .sum::<f64>()
            / actual.len() as f64)
            .sqrt();
        let rms = (expected.iter().map(|a| (*a as f64).powi(2)).sum::<f64>()
            / expected.len() as f64)
            .sqrt();
        eprintln!(
            "Qwen3 prefill/incremental RMSE={rmse}, relative={}",
            rmse / rms
        );
        assert!(rmse < 0.001 * rms);
        assert_eq!(whole.position, ids.len());
        assert_eq!(split.position, ids.len());
    }
    Ok(())
}
