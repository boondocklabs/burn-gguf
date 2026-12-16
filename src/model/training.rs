//! Adapter training, separate from cached text inference and base-weight updates.
use crate::{
    GgufLoader, Model,
    model::{
        cohere::{NorthConfig, NorthMiniCode},
        qwen::qwen2::{Qwen2, Qwen2Config},
    },
};
use anyhow::{Context, Result, bail, ensure};
use burn::tensor::{Bool, Device, Gradients, Int, Tensor, activation};
use std::{collections::BTreeMap, path::Path};

mod lora;
pub(crate) use lora::Lora;

/// Statistics from one adapter update.
#[derive(Clone, Copy, Debug)]
pub struct LoraStep {
    pub gradient_norm: f64,
    pub clip_factor: f64,
    pub changed_values: usize,
}

/// LoRA placement and initialization. Qwen2 and North adapt
/// the query and value projections of the final `last_blocks` transformer blocks.
/// Alpha equals rank (unit scaling); the output factor starts at zero.
#[derive(Clone, Copy, Debug)]
pub struct LoraConfig {
    pub rank: usize,
    pub last_blocks: usize,
    pub seed: u64,
}

/// Named, detached adapter gradients. Callers can scale and add these across
/// microbatches before applying a single update.
pub type LoraGradients = BTreeMap<String, Tensor<3>>;

/// A model that can differentiate through frozen weights and train LoRA adapters.
///
/// An optimizer step changes only adapter factors. Implementations do not need
/// to support chat templates, generation, or a decode cache.
pub trait LoraTrainable: Model {
    /// The autodiff device for inputs and adapter training.
    fn training_device(&self) -> Device;

    /// Initialize adapters on this model. Returns an error if already configured.
    fn configure_lora(&mut self, config: LoraConfig) -> Result<()>;

    /// Number of trainable adapter scalars, or zero before configuration.
    fn adapter_parameter_count(&self) -> usize;

    /// Full-context logits [batch, sequence, vocabulary] with adapter gradients.
    /// IDs must be in the vocabulary. Use right padding for ragged batches.
    fn training_logits(&self, ids: Tensor<2, Int>) -> Result<Tensor<3>>;

    /// Logits for the final input position, shaped [batch, 1, vocabulary].
    /// Models can override this to avoid materializing logits for every prefix
    /// token during on-policy sampling.
    fn sampling_logits(&self, ids: Tensor<2, Int>) -> Result<Tensor<3>> {
        let [batch, seq] = ids.dims();
        ensure!(batch > 0 && seq > 0, "sampling needs nonempty input IDs");
        let vocab = self.model_info().vocab;
        Ok(self
            .training_logits(ids)?
            .slice([0..batch, seq - 1..seq, 0..vocab]))
    }

    /// Optional shared-weight view that disables gradient tracking while
    /// sampling. Build it once per rollout group, then train on the original.
    fn sampling_view(&self) -> Option<Box<dyn LoraTrainable>> {
        None
    }

    /// Mean next-token cross entropy. `supervise`, when supplied, has the
    /// same shape as `ids`: true marks token positions to predict, false skips
    /// prompt/padding targets. The first token in each row is never a target.
    fn next_token_loss(
        &self,
        ids: Tensor<2, Int>,
        supervise: Option<Tensor<2, Bool>>,
    ) -> Result<Tensor<1>> {
        let [batch, seq] = ids.dims();
        ensure!(
            batch > 0 && seq >= 2,
            "next-token training requires at least two tokens per row"
        );
        let device = ids.device().without_autodiff();
        if let Some(mask) = &supervise {
            ensure!(
                mask.dims() == [batch, seq],
                "loss mask shape must match input IDs"
            );
            ensure!(
                mask.device().without_autodiff() == device,
                "loss mask device must match input IDs"
            );
        }

        let targets = ids.clone().slice([0..batch, 1..seq]);
        let mask = supervise.map(|m| m.slice([0..batch, 1..seq]));
        // Do not compute the unused final logits.
        let logits = self.training_logits(ids.slice([0..batch, 0..seq - 1]))?;
        causal_lm_loss(logits, targets, mask)
    }

    /// Remove adapter gradients from the backward pass without updating weights.
    fn take_adapter_gradients(&self, gradients: &mut Gradients) -> Result<LoraGradients>;

    /// Apply one globally clipped SGD update to the configured adapter factors.
    fn apply_adapter_gradients(
        &mut self,
        gradients: LoraGradients,
        learning_rate: f64,
        max_gradient_norm: f64,
    ) -> Result<LoraStep>;

    /// Backpropagate a scalar loss and apply one adapter update.
    fn train_step(
        &mut self,
        loss: Tensor<1>,
        learning_rate: f64,
        max_gradient_norm: f64,
    ) -> Result<LoraStep> {
        ensure!(
            self.adapter_parameter_count() > 0,
            "configure LoRA adapters before training"
        );
        ensure!(
            loss.dims() == [1] && loss.is_tracked(),
            "training loss must be a tracked scalar"
        );
        ensure!(
            loss.device().without_autodiff() == self.training_device().without_autodiff(),
            "training loss and model must use the same device"
        );
        ensure!(
            learning_rate.is_finite()
                && learning_rate > 0.
                && max_gradient_norm.is_finite()
                && max_gradient_norm > 0.,
            "invalid adapter optimizer settings"
        );
        let gradients = self.take_adapter_gradients(&mut loss.backward())?;
        self.apply_adapter_gradients(gradients, learning_rate, max_gradient_norm)
    }

    /// Save only the adapter factors, not the base model.
    fn save_adapter(&self, path: &Path) -> Result<()>;

    /// Restore factors into an existing adapter layout with matching base,
    /// rank, and target blocks. Optimizer state is not stored.
    fn load_adapter(&mut self, path: &Path) -> Result<()>;
}

/// Construct the training interface for a GGUF model and initialize its LoRA
/// factors. Qwen2/Qwen2.5 and North use CUDA for packed-weight backpropagation.
pub fn load_lora_model(
    loader: &GgufLoader,
    config: LoraConfig,
    device: &Device,
) -> Result<Box<dyn LoraTrainable>> {
    let arch = loader
        .model()
        .metadata()
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .context("GGUF has no general.architecture for LoRA training")?;
    match arch {
        "qwen2" => {
            ensure_cuda(device)?;
            let cfg = Qwen2Config::from_gguf(loader)?;
            config.validate(cfg.layers)?;
            let mut model = Qwen2::load(loader, cfg, device)?;
            model.configure_lora(config)?;
            Ok(Box::new(model))
        }
        "cohere2moe" => {
            ensure_cuda(device)?;
            let mut cfg = NorthConfig::from_gguf(loader)?;
            config.validate(cfg.num_layers)?;
            cfg.kv_cache_f16 = false;
            cfg.q8_activations = false;
            let mut model = NorthMiniCode::new(cfg, device);
            model.load_gguf(loader, device)?;
            model.configure_lora(config)?;
            Ok(Box::new(model))
        }
        _ => bail!(
            "LoRA training is not implemented for GGUF architecture {arch}; expected qwen2 or cohere2moe"
        ),
    }
}

impl LoraConfig {
    pub(super) fn validate(self, layer_count: usize) -> Result<()> {
        ensure!(
            self.rank > 0 && self.last_blocks > 0 && self.last_blocks <= layer_count,
            "invalid LoRA dimensions"
        );
        Ok(())
    }
}

pub(super) fn ensure_cuda(device: &Device) -> Result<()> {
    ensure!(
        matches!(
            device.clone().without_autodiff().as_dispatch(),
            burn::backend::DispatchDevice::Cube(burn_cubecl::CubeDevice::Cuda(_))
        ),
        "packed GGUF LoRA training requires CUDA"
    );
    Ok(())
}

/// Cross entropy for already aligned logits [batch, sequence, vocabulary] and
/// targets [batch, sequence]. True mask entries contribute to the mean.
/// Ignored targets may be out of vocabulary (e.g. -100); all other targets must
/// be valid vocabulary indices. An all-masked batch yields a tracked zero.
pub fn causal_lm_loss(
    logits: Tensor<3>,
    targets: Tensor<2, Int>,
    mask: Option<Tensor<2, Bool>>,
) -> Result<Tensor<1>> {
    let [batch, seq, vocab] = logits.dims();
    ensure!(
        batch > 0 && seq > 0 && vocab > 0,
        "empty language-model loss dimensions"
    );
    ensure!(
        targets.dims() == [batch, seq],
        "loss targets must match logits batch and sequence"
    );
    let device = logits.device().without_autodiff();
    ensure!(
        targets.device().without_autodiff() == device,
        "loss targets and logits must use the same device"
    );
    if let Some(ref mask) = mask {
        ensure!(
            mask.dims() == [batch, seq],
            "loss mask shape must match targets"
        );
        ensure!(
            mask.device().without_autodiff() == device,
            "loss mask and logits must use the same device"
        );
    }
    let targets = if let Some(mask) = &mask {
        targets.mask_fill(mask.clone().bool_not(), 0)
    } else {
        targets
    };
    let nll = activation::log_softmax(logits, 2)
        .gather(2, targets.reshape([batch, seq, 1]))
        .reshape([batch, seq])
        .neg();
    Ok(if let Some(mask) = mask {
        let count = mask.clone().float().sum().clamp_min(1.);
        nll.mask_fill(mask.bool_not(), 0.).sum() / count
    } else {
        nll.mean()
    })
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::loader::tests::f32_bytes;
    use burn::tensor::TensorData;
    use gguf_rs::writer::{GGUFWriter, TensorInfo};
    use half::f16;

    fn fixture(path: &Path, architecture: &str) -> Result<GgufLoader> {
        let mut writer = GGUFWriter::new(path, 3)?;
        writer.add_metadata("general.architecture", architecture);
        for (key, value) in [
            ("embedding_length", 32),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("block_count", 2),
            ("feed_forward_length", 32),
            ("context_length", 32),
        ] {
            writer.add_metadata_u32(&format!("qwen2.{key}"), value);
        }
        writer.add_metadata_f32("qwen2.rope.freq_base", 10_000.);
        writer.add_metadata_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6);
        let mut tensors = Vec::new();
        let q8 = |rows: usize, salt: usize| {
            (0..rows)
                .flat_map(|row| {
                    f16::from_f32(0.015)
                        .to_le_bytes()
                        .into_iter()
                        .chain((0..32).map(move |col| {
                            ((row * 23 + col * 53 + row * col * 11 + salt * 19) as i32 % 29 - 14)
                                as i8 as u8
                        }))
                })
                .collect::<Vec<_>>()
        };
        tensors.push(("token_embd.weight".into(), vec![32, 32], 8, q8(32, 1)));
        tensors.push((
            "output_norm.weight".into(),
            vec![32],
            0,
            f32_bytes(&[1.; 32]),
        ));
        for i in 0..2 {
            for name in ["attn_norm", "ffn_norm"] {
                tensors.push((
                    format!("blk.{i}.{name}.weight"),
                    vec![32],
                    0,
                    f32_bytes(&[1.; 32]),
                ));
            }
            for (j, (name, rows, bias)) in [
                ("attn_q", 32, true),
                ("attn_k", 16, true),
                ("attn_v", 16, true),
                ("attn_output", 32, false),
                ("ffn_gate", 32, false),
                ("ffn_up", 32, false),
                ("ffn_down", 32, false),
            ]
            .into_iter()
            .enumerate()
            {
                tensors.push((
                    format!("blk.{i}.{name}.weight"),
                    vec![32, rows as u64],
                    8,
                    q8(rows, i * 7 + j + 2),
                ));
                if bias {
                    tensors.push((
                        format!("blk.{i}.{name}.bias"),
                        vec![rows as u64],
                        0,
                        f32_bytes(&vec![0.; rows]),
                    ));
                }
            }
        }
        for (name, shape, dtype, _) in &tensors {
            writer.add_tensor(TensorInfo {
                name: name.clone(),
                shape: shape.clone(),
                dtype: *dtype,
            });
        }
        writer.write()?;
        for (i, (_, _, _, bytes)) in tensors.iter().enumerate() {
            writer.write_tensor_data(i, bytes)?;
        }
        writer.finalize()?;
        GgufLoader::open(path.to_str().unwrap())
    }

    #[test]
    fn lora_loader_rejects_unsupported_architecture_and_invalid_config() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let unsupported = fixture(&tmp.path().join("unsupported.gguf"), "qwen3")?;
        let invalid = LoraConfig {
            rank: 0,
            last_blocks: 1,
            seed: 42,
        };
        let device = Device::cuda(0);
        let error = load_lora_model(&unsupported, invalid, &device)
            .err()
            .context("unsupported architecture accepted")?;
        assert!(
            error
                .to_string()
                .contains("not implemented for GGUF architecture qwen3")
        );
        let qwen2 = fixture(&tmp.path().join("qwen2.gguf"), "qwen2")?;
        let error = load_lora_model(&qwen2, invalid, &device)
            .err()
            .context("invalid adapter config accepted")?;
        assert!(error.to_string().contains("invalid LoRA dimensions"));
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA; uses a generated GGUF fixture, no checkpoint download"]
    fn lora_cuda_training_updates_only_adapters_and_round_trips() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let loader = fixture(&tmp.path().join("tiny.gguf"), "qwen2")?;
        let device = Device::cuda(0);
        let config = LoraConfig {
            rank: 4,
            last_blocks: 1,
            seed: 42,
        };
        let mut restored = load_lora_model(&loader, config, &device)?;
        assert_eq!(restored.model_info().architecture, "qwen2");
        assert_eq!(restored.model_info().context, 32);
        assert_eq!(restored.model_info().vocab, 32);
        let device = restored.training_device();
        let ids = || {
            Tensor::<2, Int>::from_data(
                TensorData::new(vec![1i32, 2, 3, 4, 4, 3, 2, 0], [2, 4]),
                &device,
            )
        };
        let mask = || {
            Tensor::<2, Bool>::from_data(
                TensorData::new(
                    vec![false, false, true, true, false, true, true, false],
                    [2, 4],
                ),
                &device,
            )
        };
        let mut concrete = Qwen2::load(&loader, Qwen2Config::from_gguf(&loader)?, &device)?;
        let frozen = concrete.frozen_fingerprint()?;
        let base = concrete
            .logits(concrete.hidden(ids()))
            .try_to_data()?
            .try_to_vec::<f32>()?;
        let trainer: &mut dyn LoraTrainable = &mut concrete;
        assert!(trainer.training_logits(ids()).is_err());
        trainer.configure_lora(config)?;
        assert!(trainer.configure_lora(config).is_err());
        assert_eq!(trainer.adapter_parameter_count(), 4 * (32 + 32 + 32 + 16));
        let initial = trainer.training_logits(ids())?;
        assert!(initial.is_tracked());
        assert!(
            initial
                .try_to_data()?
                .try_to_vec::<f32>()?
                .iter()
                .zip(base)
                .all(|(a, b)| (*a - b).abs() < 1e-5)
        );

        let baseline = trainer.next_token_loss(ids(), Some(mask()))?;
        let old_loss = baseline.clone().try_into_scalar::<f32>()?;
        let stats = trainer.train_step(baseline, 0.01, 1.)?;
        assert!(stats.gradient_norm > 0. && stats.changed_values > 0);
        let new_loss = trainer
            .next_token_loss(ids(), Some(mask()))?
            .try_into_scalar::<f32>()?;
        assert!(
            new_loss.is_finite() && new_loss < old_loss,
            "{old_loss} -> {new_loss}"
        );

        let mut grads = trainer.next_token_loss(ids(), Some(mask()))?.backward();
        let factors = trainer.take_adapter_gradients(&mut grads)?;
        assert_eq!(factors.len(), 4);
        assert!(factors.keys().all(|name| name.starts_with("blk.1.")));
        assert!(factors.values().all(|g| !g.is_tracked()));
        let stats = trainer.apply_adapter_gradients(factors, 0.01, 0.0001)?;
        assert!(stats.gradient_norm > 0. && stats.changed_values > 0 && stats.clip_factor < 1.);

        let checkpoint = tmp.path().join("adapter.gguf");
        trainer.save_adapter(&checkpoint)?;
        restored.load_adapter(&checkpoint)?;
        let trained = trainer
            .training_logits(ids())?
            .try_to_data()?
            .try_to_vec::<f32>()?;
        let round_trip = restored
            .training_logits(ids())?
            .try_to_data()?
            .try_to_vec::<f32>()?;
        assert!(
            trained
                .iter()
                .zip(round_trip)
                .all(|(a, b)| (*a - b).abs() < 1e-5)
        );
        assert_eq!(concrete.frozen_fingerprint()?, frozen);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA; no checkpoint download"]
    fn lora_cuda_loss_masks_ignore_labels_and_keeps_autodiff() -> Result<()> {
        let device = Device::cuda(0).autodiff();
        let logits = Tensor::<3>::from_data(
            TensorData::new(vec![0f32, 0., 0., 2., 0., 1.], [1, 3, 2]),
            &device,
        )
        .require_grad();
        let targets =
            Tensor::<2, Int>::from_data(TensorData::new(vec![0i32, -100, 1], [1, 3]), &device);
        let mask = |values| Tensor::<2, Bool>::from_data(TensorData::new(values, [1, 3]), &device);
        let loss = causal_lm_loss(
            logits.clone(),
            targets.clone(),
            Some(mask(vec![true, false, true])),
        )?;
        let expected = (2f32.ln() + (-1f32).exp().ln_1p()) / 2.;
        assert!((loss.clone().try_into_scalar::<f32>()? - expected).abs() < 1e-6);
        let gradient = logits
            .grad(&loss.backward())
            .context("missing logit gradient")?;
        let gradient = gradient.try_to_data()?.try_to_vec::<f32>()?;
        assert_eq!(&gradient[2..4], &[0., 0.]);
        let masked = causal_lm_loss(logits, targets, Some(mask(vec![false, false, false])))?;
        assert!(masked.is_tracked());
        assert_eq!(masked.try_into_scalar::<f32>()?, 0.);
        Ok(())
    }
}
