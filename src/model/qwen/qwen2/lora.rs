//! Native F32 GGUF LoRA factors; base projections only supply input adjoints.
use super::Qwen2;
use crate::model::adapter_checkpoint;
use crate::{
    model::training::{
        Lora, LoraConfig, LoraGradients, LoraStep, LoraTrainable, ensure_training_device,
    },
    packed::PackedWeight,
};
use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, Gradients, Int, Tensor};
use std::{collections::BTreeMap, path::Path};

impl Qwen2 {
    /// alpha = rank, hence scaling alpha/rank = 1. B starts at zero.
    pub fn enable_lora(
        &mut self,
        rank: usize,
        last_blocks: usize,
        mut seed: u64,
        device: &Device,
    ) -> Result<()> {
        let config = LoraConfig {
            rank,
            last_blocks,
            seed,
        };
        config.validate(self.cfg.layers)?;
        self.ensure_lora_device(device)?;
        ensure!(self.adapter_weights().is_empty(), "LoRA already enabled");
        let device = device.clone().autodiff();
        let first = self.cfg.layers - last_blocks;
        let mut adapters = Vec::with_capacity(last_blocks);
        for _ in first..self.cfg.layers {
            let q = Lora::new(
                self.cfg.hidden,
                self.cfg.heads * self.cfg.head_dim,
                rank,
                &mut seed,
                &device,
            )?;
            let v = Lora::new(
                self.cfg.hidden,
                self.cfg.kv_heads * self.cfg.head_dim,
                rank,
                &mut seed,
                &device,
            )?;
            adapters.push((q, v));
        }
        for (block, (q, v)) in self.blocks[first..].iter_mut().zip(adapters) {
            block.q.lora = Some(q);
            block.v.lora = Some(v);
        }
        Ok(())
    }
    fn ensure_lora_device(&self, device: &Device) -> Result<()> {
        ensure_training_device(device)?;
        ensure!(
            self.norm.gamma.val().device().without_autodiff() == device.clone().without_autodiff(),
            "LoRA adapters and base model must use the same device"
        );
        Ok(())
    }

    pub fn adapter_weights(&self) -> Vec<(String, PackedWeight)> {
        let mut weights = Vec::new();
        for (i, block) in self.blocks.iter().enumerate() {
            for (projection, adapter) in [("attn_q", &block.q.lora), ("attn_v", &block.v.lora)] {
                if let Some(adapter) = adapter {
                    weights.push((format!("blk.{i}.{projection}.lora_a"), adapter.a.clone()));
                    weights.push((format!("blk.{i}.{projection}.lora_b"), adapter.b.clone()));
                }
            }
        }
        weights
    }
    pub fn lora_parameter_count(&self) -> usize {
        self.adapter_weights()
            .iter()
            .map(|(_, w)| w.shape().iter().product::<usize>())
            .sum()
    }
    /// Share frozen packed buffers but disable adapter tracking for bounded-memory inference.
    pub fn inference_copy(&self) -> Self {
        let mut copy = self.clone();
        for block in &mut copy.blocks {
            for adapter in [&mut block.q.lora, &mut block.v.lora].into_iter().flatten() {
                adapter.a = adapter.a.inference_view();
                adapter.b = adapter.b.inference_view();
            }
        }
        copy
    }
    pub fn lora_gradients(&self, gradients: &mut Gradients) -> Result<BTreeMap<String, Tensor<3>>> {
        self.adapter_weights()
            .into_iter()
            .map(|(name, w)| {
                let g = w
                    .grad_remove(gradients)
                    .with_context(|| format!("missing LoRA gradient: {name}"))?;
                Ok((name, g))
            })
            .collect()
    }
    pub fn lora_step(
        &mut self,
        gradients: &mut Gradients,
        rate: f64,
        max_norm: f64,
    ) -> Result<LoraStep> {
        let gradients = self.lora_gradients(gradients)?;
        self.lora_step_accumulated(gradients, rate, max_norm)
    }
    /// Apply one clipped update after accumulating a complete external VJP batch.
    pub fn lora_step_accumulated(
        &mut self,
        mut gradients: BTreeMap<String, Tensor<3>>,
        rate: f64,
        max_norm: f64,
    ) -> Result<LoraStep> {
        ensure!(
            rate.is_finite() && rate > 0. && max_norm.is_finite() && max_norm > 0.,
            "invalid adapter optimizer settings"
        );
        let mut proposed = BTreeMap::new();
        let mut norm_squared = 0f64;
        for (name, weight) in self.adapter_weights() {
            let gradient = gradients
                .remove(&name)
                .with_context(|| format!("missing accumulated LoRA gradient: {name}"))?;
            ensure!(
                gradient.dims() == weight.shape(),
                "LoRA gradient shape mismatch"
            );
            let values = gradient.to_data().try_to_vec::<f32>()?;
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "nonfinite adapter gradient: {name}"
            );
            norm_squared += values.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
            proposed.insert(name, (weight, gradient));
        }
        ensure!(
            !proposed.is_empty() && gradients.is_empty(),
            "missing or extra adapters"
        );
        let gradient_norm = norm_squared.sqrt();
        let clip_factor = (max_norm / gradient_norm.max(1e-30)).min(1.);
        let mut updated = BTreeMap::new();
        let mut changed_values = 0;
        for (name, (weight, gradient)) in proposed {
            let (weight, changed) = weight.updated_sgd(gradient, rate * clip_factor, 0)?;
            changed_values += changed;
            updated.insert(name, weight);
        }
        self.replace_adapters(updated)?;
        Ok(LoraStep {
            gradient_norm,
            clip_factor,
            changed_values,
        })
    }
    fn replace_adapters(&mut self, mut weights: BTreeMap<String, PackedWeight>) -> Result<()> {
        for (i, block) in self.blocks.iter_mut().enumerate() {
            for (projection, adapter) in
                [("attn_q", &mut block.q.lora), ("attn_v", &mut block.v.lora)]
            {
                if let Some(adapter) = adapter {
                    adapter.a = weights
                        .remove(&format!("blk.{i}.{projection}.lora_a"))
                        .context("missing A")?;
                    adapter.b = weights
                        .remove(&format!("blk.{i}.{projection}.lora_b"))
                        .context("missing B")?;
                }
            }
        }
        Ok(())
    }
    pub fn save_lora(&self, path: &Path) -> Result<()> {
        adapter_checkpoint::save(path, "qwen2_lora", &self.adapter_weights())
    }
    pub fn load_lora(&mut self, path: &Path, device: &Device) -> Result<()> {
        self.ensure_lora_device(device)?;
        let proposed =
            adapter_checkpoint::load(path, "qwen2_lora", self.adapter_weights(), device)?;
        self.replace_adapters(proposed)
    }
    /// Hash all frozen parameter bytes, including norms and biases, for mutation checks.
    pub fn frozen_fingerprint(&self) -> Result<u64> {
        let mut hash = 14695981039346656037u64;
        let mut update = |bytes: &[u8]| {
            for byte in bytes {
                hash = (hash ^ *byte as u64).wrapping_mul(1099511628211);
            }
        };
        update(
            &self
                .embedding
                .weight
                .as_ref()
                .context("missing embedding")?
                .gguf_bytes()?,
        );
        update(
            &self
                .head
                .weight
                .as_ref()
                .context("missing head")?
                .gguf_bytes()?,
        );
        for block in &self.blocks {
            for projection in [
                &block.q,
                &block.k,
                &block.v,
                &block.out,
                &block.gate,
                &block.up,
                &block.down,
            ] {
                let weight = projection
                    .weight
                    .weight
                    .as_ref()
                    .context("missing base projection")?;
                ensure!(!weight.is_trainable(), "base weight has gradient leaf");
                update(&weight.gguf_bytes()?);
                if let Some(bias) = &projection.bias {
                    update(
                        &bias
                            .to_data()
                            .try_to_vec::<f32>()?
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>(),
                    );
                }
            }
            for norm in [&block.norm, &block.post_norm] {
                update(
                    &norm
                        .gamma
                        .val()
                        .to_data()
                        .try_to_vec::<f32>()?
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                );
            }
        }
        update(
            &self
                .norm
                .gamma
                .val()
                .to_data()
                .try_to_vec::<f32>()?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        Ok(hash)
    }
}

impl LoraTrainable for Qwen2 {
    fn training_device(&self) -> Device {
        self.norm.gamma.val().device().autodiff()
    }

    fn configure_lora(&mut self, config: LoraConfig) -> Result<()> {
        self.enable_lora(
            config.rank,
            config.last_blocks,
            config.seed,
            &self.training_device(),
        )
    }

    fn adapter_parameter_count(&self) -> usize {
        self.lora_parameter_count()
    }

    fn training_logits(&self, ids: Tensor<2, Int>) -> Result<Tensor<3>> {
        let [batch, seq] = ids.dims();
        ensure!(
            batch > 0 && seq > 0 && seq <= self.cfg.context,
            "invalid LoRA input dimensions"
        );
        self.ensure_lora_device(&ids.device())?;
        ensure!(
            self.blocks.iter().any(|block| block
                .q
                .lora
                .as_ref()
                .is_some_and(|lora| lora.a.is_trainable())),
            "configure trainable LoRA adapters before computing logits"
        );
        Ok(self.logits(self.hidden(ids)))
    }

    fn take_adapter_gradients(&self, gradients: &mut Gradients) -> Result<LoraGradients> {
        ensure!(
            self.adapter_parameter_count() > 0,
            "no configured LoRA adapters"
        );
        self.lora_gradients(gradients)
    }

    fn apply_adapter_gradients(
        &mut self,
        gradients: LoraGradients,
        learning_rate: f64,
        max_gradient_norm: f64,
    ) -> Result<LoraStep> {
        self.lora_step_accumulated(gradients, learning_rate, max_gradient_norm)
    }

    fn save_adapter(&self, path: &Path) -> Result<()> {
        self.save_lora(path)
    }

    fn load_adapter(&mut self, path: &Path) -> Result<()> {
        self.load_lora(path, &self.training_device())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GgufLoader;
    use burn::tensor::{Int, TensorData};
    #[test]
    #[ignore = "requires CubeCL and QWEN_GGUF model path"]
    fn qwen_lora_microbatch_vjp_parity() -> Result<()> {
        let device = Device::default().autodiff();
        let loader = GgufLoader::open(&std::env::var("QWEN_GGUF")?)?;
        let cfg = super::super::Qwen2Config::from_gguf(&loader)?;
        let mut model = Qwen2::load(&loader, cfg.clone(), &device)?;
        let prefix = model.prefix(
            Tensor::<2, Int>::from_data(
                TensorData::new(vec![1, 2, 3, 4, 5, 6, 7], [1, 7]),
                &device,
            ),
            cfg.layers - 4,
        );
        model.enable_lora(8, 4, 42, &device)?;
        let frozen = model.frozen_fingerprint()?;
        let tracked = model.hidden_from_prefix(prefix.clone(), cfg.layers - 4);
        let inference = model
            .inference_copy()
            .hidden_from_prefix(prefix.clone().without_autodiff(), cfg.layers - 4);
        ensure!(
            !inference.is_tracked(),
            "inference retained an autodiff graph"
        );
        let a = tracked.to_data().try_to_vec::<f32>()?;
        let b = inference.to_data().try_to_vec::<f32>()?;
        ensure!(
            a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-4),
            "inference forward mismatch"
        );
        let batch = Tensor::cat(vec![prefix.clone(), prefix.clone() * 0.9], 0);
        let h = model
            .hidden_from_prefix(batch, cfg.layers - 4)
            .slice([0..2, 6..7, 0..16]);
        let mut grads = h.square().mean().backward();
        let joint = model.lora_gradients(&mut grads)?;
        let mut accumulated: BTreeMap<String, Tensor<3>> = BTreeMap::new();
        for factor in [1., 0.9] {
            let h = model
                .hidden_from_prefix(prefix.clone() * factor, cfg.layers - 4)
                .slice([0..1, 6..7, 0..16]);
            let mut g = (h.square().sum() / 32.).backward();
            for (name, value) in model.lora_gradients(&mut g)? {
                let sum = if let Some(old) = accumulated.remove(&name) {
                    old + value
                } else {
                    value
                };
                accumulated.insert(name, sum);
            }
        }
        for (name, g) in &joint {
            let x = g.to_data().try_to_vec::<f32>()?;
            let y = accumulated[name].to_data().try_to_vec::<f32>()?;
            let error = x
                .iter()
                .zip(&y)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            let norm = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
            ensure!(
                error < 0.003 * norm + 1e-5,
                "microbatch VJP mismatch {name}: {error} / {norm}"
            );
        }
        let stats = model.lora_step_accumulated(accumulated, 0.001, 1.)?;
        ensure!(
            stats.gradient_norm > 0. && stats.changed_values > 0,
            "no accumulated update"
        );
        ensure!(model.frozen_fingerprint()? == frozen, "frozen base changed");
        println!(
            "inference graph disabled; microbatch VJP parity passed; norm={} changed={}",
            stats.gradient_norm, stats.changed_values
        );
        Ok(())
    }
    fn objective(model: &Qwen2, prefix: &Tensor<3>) -> Tensor<1> {
        let h = model.hidden_from_prefix(prefix.clone(), model.cfg.layers - 4);
        h.slice([0..1, 6..7, 0..16]).square().mean()
    }
    #[test]
    #[ignore = "requires CubeCL and QWEN_GGUF model path"]
    fn qwen_lora_gradients_freeze_and_checkpoint() -> Result<()> {
        let path = std::env::var("QWEN_GGUF")?;
        let device = Device::default().autodiff();
        let loader = GgufLoader::open(&path)?;
        let cfg = super::super::Qwen2Config::from_gguf(&loader)?;
        let mut model = Qwen2::load(&loader, cfg.clone(), &device)?;
        let ids = || {
            Tensor::<2, Int>::from_data(
                TensorData::new((1i32..=17).collect::<Vec<_>>(), [1, 17]),
                &device,
            )
        };
        let expected = model.hidden(ids()).to_data().try_to_vec::<f32>()?;
        let prefix = model.prefix(ids(), cfg.layers - 4);
        let prefix = Tensor::<3>::from_data(prefix.to_data(), &device);
        let frozen = model.frozen_fingerprint()?;
        model.enable_lora(8, 4, 42, &device)?;
        ensure!(
            model.lora_parameter_count() == 204800,
            "wrong Qwen2.5-3B adapter size"
        );
        let actual = model
            .hidden_from_prefix(prefix.clone(), cfg.layers - 4)
            .to_data()
            .try_to_vec::<f32>()?;
        let zero_error = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("zero LoRA max absolute hidden error: {zero_error}");
        ensure!(
            zero_error < 2e-4,
            "zero LoRA changed frozen outputs: {zero_error}"
        );
        // Batched tail and right-padding preserve preceding token representations.
        let short = prefix.clone().slice([0..1, 0..4, 0..cfg.hidden]);
        let separate = model
            .hidden_from_prefix(short.clone(), cfg.layers - 4)
            .to_data()
            .try_to_vec::<f32>()?;
        let padded = Tensor::cat(vec![short, Tensor::zeros([1, 13, cfg.hidden], &device)], 1);
        let batch =
            model.hidden_from_prefix(Tensor::cat(vec![padded, prefix.clone()], 0), cfg.layers - 4);
        let first = batch
            .clone()
            .slice([0..1, 0..4, 0..cfg.hidden])
            .to_data()
            .try_to_vec::<f32>()?;
        let second = batch
            .slice([1..2, 0..17, 0..cfg.hidden])
            .to_data()
            .try_to_vec::<f32>()?;
        let max_error = first
            .iter()
            .zip(&separate)
            .chain(second.iter().zip(&actual))
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        ensure!(max_error < 2e-4, "batched/padded tail mismatch {max_error}");
        let weights: BTreeMap<_, _> = model.adapter_weights().into_iter().collect();
        let grads = objective(&model, &prefix).backward();
        let mut checked = 0;
        for (name, weight) in &weights {
            let values = weight
                .grad(&grads)
                .context("no adapter gradient")?
                .to_data()
                .try_to_vec::<f32>()?;
            if name.ends_with("lora_a") {
                ensure!(
                    values.iter().all(|v| *v == 0.),
                    "zero-B initialization should give zero A gradients"
                );
                continue;
            }
            ensure!(
                values.iter().any(|v| v.abs() > 1e-8),
                "zero B gradient: {name}"
            );
            if !name.starts_with("blk.32.") && !name.starts_with("blk.35.") {
                continue;
            }
            let (index, &analytic) = values
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
            let mut losses: Vec<f32> = Vec::new();
            for sign in [-1f32, 1.] {
                let mut proposed = weights.clone();
                let mut bytes = weight.gguf_bytes()?;
                bytes[index * 4..index * 4 + 4].copy_from_slice(&(sign * 0.01).to_le_bytes());
                proposed.insert(
                    name.clone(),
                    PackedWeight::from_gguf(&bytes, weight.shape().into(), 0, &device)?
                        .require_grad(),
                );
                model.replace_adapters(proposed)?;
                losses.push(objective(&model, &prefix).into_scalar());
            }
            let numerical = (losses[1] - losses[0]) / 0.02;
            ensure!(
                (numerical - analytic).abs() < 0.03 * analytic.abs() + 0.002,
                "finite difference {name}: analytic={analytic} numerical={numerical}"
            );
            eprintln!("finite difference {name}: analytic={analytic} numerical={numerical}");
            checked += 1;
            model.replace_adapters(weights.clone())?;
        }
        ensure!(checked == 4, "missing finite difference checks");
        // Socket-boundary VJP equals an uninterrupted backward pass into every adapter.
        let h = model
            .hidden_from_prefix(prefix.clone(), cfg.layers - 4)
            .slice([0..1, 6..7, 0..16]);
        let direct = h.clone().square().mean().backward();
        let h = model
            .hidden_from_prefix(prefix.clone(), cfg.layers - 4)
            .slice([0..1, 6..7, 0..16]);
        let leaf = Tensor::<3>::from_data(h.to_data(), &device).require_grad();
        let remote = leaf.clone().square().mean().backward();
        let dz = leaf.grad(&remote).context("missing boundary adjoint")?;
        let mut split = (h * dz).sum().backward();
        for (name, weight) in model.adapter_weights() {
            let expected = weight
                .grad(&direct)
                .context("missing direct gradient")?
                .to_data()
                .try_to_vec::<f32>()?;
            let actual = weight
                .grad(&split)
                .context("missing split gradient")?
                .to_data()
                .try_to_vec::<f32>()?;
            ensure!(
                expected
                    .iter()
                    .zip(actual)
                    .all(|(a, b)| (a - b).abs() < 1e-5),
                "split mismatch {name}"
            );
        }
        let step = model.lora_step(&mut split, 0.001, 1.)?;
        ensure!(
            step.gradient_norm > 0. && step.changed_values > 0,
            "no adapter update"
        );
        let mut grads = objective(&model, &prefix).backward();
        for (name, weight) in model.adapter_weights() {
            ensure!(
                weight
                    .grad(&grads)
                    .context("missing gradient")?
                    .to_data()
                    .try_to_vec::<f32>()?
                    .iter()
                    .any(|v| v.abs() > 1e-12),
                "second-step gradient zero {name}"
            );
        }
        model.lora_step(&mut grads, 0.001, 1.)?;
        ensure!(frozen == model.frozen_fingerprint()?, "base changed");
        let checkpoint =
            std::env::temp_dir().join(format!("qwen-lora-{}.gguf", std::process::id()));
        model.save_lora(&checkpoint)?;
        let expected: f32 = objective(&model, &prefix).into_scalar();
        model.replace_adapters(weights)?;
        model.load_lora(&checkpoint, &device)?;
        ensure!(
            expected == objective(&model, &prefix).into_scalar::<f32>(),
            "adapter reload changed outputs"
        );
        std::fs::remove_file(checkpoint)?;
        eprintln!(
            "LoRA: 204800 parameters, zero-init parity, padded batching, 4 finite differences, split VJP, second-step A/B gradients, frozen-byte check, GGUF roundtrip passed"
        );
        Ok(())
    }
}
