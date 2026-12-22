//! North attention LoRA with a differentiable routed MoE tail.
use super::NorthMiniCode;
use crate::model::adapter_checkpoint;
use crate::{
    model::training::{
        Lora, LoraConfig, LoraGradients, LoraStep, LoraTrainable, ensure_training_device,
    },
    packed::PackedWeight,
};
use anyhow::{Context, Result, ensure};
use burn::{
    module::Module,
    tensor::{Device, Gradients, Int, Tensor},
};
use std::{collections::BTreeMap, path::Path};

impl NorthMiniCode {
    /// Attach a saved LoRA to a freshly loaded decoder for cached inference.
    /// Keep the decoder's original attention backend and KV precision. Only
    /// detached factors may participate in CUDA graph capture and verification.
    pub fn with_lora_adapter(mut self, config: LoraConfig, path: &Path) -> Result<Self> {
        let modes: Vec<_> = self
            .layers
            .iter()
            .map(|block| (block.attn.reference, block.attn.kv_cache_f16))
            .collect();
        self.configure_lora(config)?;
        self.load_adapter(path)?;
        for (block, (reference, kv_cache_f16)) in self.layers.iter_mut().zip(modes) {
            let attn = &mut block.attn;
            for adapter in [&mut attn.q_lora, &mut attn.v_lora].into_iter().flatten() {
                adapter.a = adapter.a.inference_view();
                adapter.b = adapter.b.inference_view();
            }
            attn.reference = reference;
            attn.kv_cache_f16 = kv_cache_f16;
        }
        Ok(self)
    }

    fn inference_copy(&self) -> Self {
        let mut copy = self.valid();
        for block in &mut copy.layers {
            for adapter in [&mut block.attn.q_lora, &mut block.attn.v_lora]
                .into_iter()
                .flatten()
            {
                adapter.a = adapter.a.inference_view();
                adapter.b = adapter.b.inference_view();
            }
        }
        copy
    }

    fn adapter_weights(&self) -> Vec<(String, PackedWeight)> {
        let mut weights = Vec::new();
        for (i, block) in self.layers.iter().enumerate() {
            for (name, adapter) in [
                ("attn_q", &block.attn.q_lora),
                ("attn_v", &block.attn.v_lora),
            ] {
                if let Some(adapter) = adapter {
                    weights.push((format!("blk.{i}.{name}.lora_a"), adapter.a.clone()));
                    weights.push((format!("blk.{i}.{name}.lora_b"), adapter.b.clone()));
                }
            }
        }
        weights
    }

    fn replace_adapters(&mut self, mut weights: BTreeMap<String, PackedWeight>) -> Result<()> {
        for (i, block) in self.layers.iter_mut().enumerate() {
            for (name, adapter) in [
                ("attn_q", &mut block.attn.q_lora),
                ("attn_v", &mut block.attn.v_lora),
            ] {
                if let Some(adapter) = adapter {
                    adapter.a = weights
                        .remove(&format!("blk.{i}.{name}.lora_a"))
                        .context("missing LoRA A")?;
                    adapter.b = weights
                        .remove(&format!("blk.{i}.{name}.lora_b"))
                        .context("missing LoRA B")?;
                }
            }
        }
        ensure!(weights.is_empty(), "extra LoRA factors");
        Ok(())
    }

    fn check_training_device(&self, device: &Device) -> Result<()> {
        ensure_training_device(device)?;
        ensure!(
            self.final_norm.gamma.val().device().without_autodiff()
                == device.clone().without_autodiff(),
            "LoRA adapters and North must use the same device"
        );
        Ok(())
    }
}

impl LoraTrainable for NorthMiniCode {
    fn training_device(&self) -> Device {
        self.final_norm.gamma.val().device().autodiff()
    }

    fn configure_lora(&mut self, config: LoraConfig) -> Result<()> {
        config.validate(self.layers.len())?;
        self.check_training_device(&self.training_device())?;
        ensure!(!self.q8_activations, "North LoRA requires F32 activations");
        ensure!(self.adapter_weights().is_empty(), "LoRA already enabled");
        let mut seed = config.seed;
        let device = self.training_device();
        let first = self.layers.len() - config.last_blocks;
        let mut adapters = Vec::with_capacity(config.last_blocks);
        for block in &self.layers[first..] {
            adapters.push((
                Lora::new(
                    block.attn.q_proj.weight.as_ref().unwrap().desc.columns,
                    block.attn.q_proj.weight.as_ref().unwrap().desc.rows,
                    config.rank,
                    &mut seed,
                    &device,
                )?,
                Lora::new(
                    block.attn.v_proj.weight.as_ref().unwrap().desc.columns,
                    block.attn.v_proj.weight.as_ref().unwrap().desc.rows,
                    config.rank,
                    &mut seed,
                    &device,
                )?,
            ));
        }
        for (block, (q, v)) in self.layers[first..].iter_mut().zip(adapters) {
            block.attn.reference = true;
            block.attn.kv_cache_f16 = false;
            block.attn.q_lora = Some(q);
            block.attn.v_lora = Some(v);
        }
        Ok(())
    }

    fn adapter_parameter_count(&self) -> usize {
        self.adapter_weights()
            .iter()
            .map(|(_, w)| w.shape().iter().product::<usize>())
            .sum()
    }

    fn training_logits(&self, ids: Tensor<2, Int>) -> Result<Tensor<3>> {
        let [batch, seq] = ids.dims();
        ensure!(
            batch > 0 && seq > 0 && seq <= self.context,
            "invalid North LoRA input dimensions"
        );
        self.check_training_device(&ids.device())?;
        ensure!(
            self.adapter_parameter_count() > 0,
            "configure LoRA adapters before training"
        );
        // Frozen prefix blocks use CubeCL cache kernels without an
        // autodiff implementation. Adapter blocks switch to reference
        // attention and create their tracked tensors from the LoRA factors.
        let device = ids.device().without_autodiff();
        Ok(self.forward(ids, &device))
    }

    fn sampling_logits(&self, ids: Tensor<2, Int>) -> Result<Tensor<3>> {
        let [batch, seq] = ids.dims();
        ensure!(
            batch > 0 && seq > 0 && seq <= self.context,
            "invalid North sampling dimensions"
        );
        self.check_training_device(&ids.device())?;
        ensure!(
            self.adapter_parameter_count() > 0,
            "configure LoRA adapters before sampling"
        );
        let device = ids.device().without_autodiff();
        Ok(self.forward_cached(ids, &device, &mut self.new_cache()))
    }

    fn sampling_view(&self) -> Option<Box<dyn LoraTrainable>> {
        Some(Box::new(self.inference_copy()))
    }

    fn take_adapter_gradients(&self, gradients: &mut Gradients) -> Result<LoraGradients> {
        ensure!(
            self.adapter_parameter_count() > 0,
            "no configured LoRA adapters"
        );
        self.adapter_weights()
            .into_iter()
            .map(|(name, weight)| {
                let grad = weight
                    .grad_remove(gradients)
                    .with_context(|| format!("missing LoRA gradient: {name}"))?;
                Ok((name, grad))
            })
            .collect()
    }

    fn apply_adapter_gradients(
        &mut self,
        mut gradients: LoraGradients,
        learning_rate: f64,
        max_gradient_norm: f64,
    ) -> Result<LoraStep> {
        ensure!(
            learning_rate.is_finite()
                && learning_rate > 0.
                && max_gradient_norm.is_finite()
                && max_gradient_norm > 0.,
            "invalid adapter optimizer settings"
        );
        let mut proposed = Vec::new();
        let mut squared_norm = 0f64;
        for (name, weight) in self.adapter_weights() {
            let gradient = gradients
                .remove(&name)
                .with_context(|| format!("missing LoRA gradient: {name}"))?;
            ensure!(
                gradient.dims() == weight.shape(),
                "LoRA gradient shape mismatch: {name}"
            );
            let values = gradient.clone().to_data().try_to_vec::<f32>()?;
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "nonfinite LoRA gradient: {name}"
            );
            squared_norm += values.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>();
            proposed.push((name, weight, gradient));
        }
        ensure!(
            !proposed.is_empty() && gradients.is_empty(),
            "missing or extra adapters"
        );
        let gradient_norm = squared_norm.sqrt();
        let clip_factor = (max_gradient_norm / gradient_norm.max(1e-30)).min(1.);
        let mut updated = BTreeMap::new();
        let mut changed_values = 0;
        for (name, weight, gradient) in proposed {
            let (weight, changed) = weight.updated_sgd(gradient, learning_rate * clip_factor, 0)?;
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

    fn save_adapter(&self, path: &Path) -> Result<()> {
        adapter_checkpoint::save(path, "cohere2moe_lora", &self.adapter_weights())
    }

    fn load_adapter(&mut self, path: &Path) -> Result<()> {
        self.check_training_device(&self.training_device())?;
        let proposed = adapter_checkpoint::load(
            path,
            "cohere2moe_lora",
            self.adapter_weights(),
            &self.training_device(),
        )?;
        self.replace_adapters(proposed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{loader::tests::f32_bytes, model::cohere::NorthConfig};
    use burn::tensor::{Shape, TensorData};

    // Three blocks place an adapted MoE block before another adapted MoE
    // block, so the earlier adapter's adjoint crosses routed expert work.
    fn tiny_model(device: &Device) -> Result<NorthMiniCode> {
        let cfg = NorthConfig {
            vocab_size: 32,
            hidden_size: 32,
            num_layers: 3,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 16,
            prefix_dense_intermediate_size: 32,
            num_experts: 3,
            top_k: 2,
            sliding_pattern: vec![false; 3],
            leading_dense_layers: 1,
            kv_cache_f16: false,
            ..NorthConfig::default()
        };
        let mut model = NorthMiniCode::new(cfg, device);
        let packed = |shape: Vec<usize>, salt: usize| -> Result<PackedWeight> {
            let count = shape.iter().product();
            let values: Vec<f32> = (0..count)
                .map(|i| (((i * 37 + salt * 23) % 31) as f32 - 15.) * 0.008)
                .collect();
            let shape = match shape.as_slice() {
                [a, b] => Shape::new([*a, *b]),
                [a, b, c] => Shape::new([*a, *b, *c]),
                _ => unreachable!(),
            };
            Ok(PackedWeight::from_gguf(
                &f32_bytes(&values),
                shape,
                0,
                device,
            )?)
        };
        let embedding = packed(vec![32, 32], 1)?;
        model.tok_embeddings.load(embedding.clone());
        model.lm_head.load(embedding);
        for (i, block) in model.layers.iter_mut().enumerate() {
            // Exercise CubeCL cache kernels in the frozen prefix.
            block.attn.reference = i != 0;
            block.attn.q_proj.load(packed(vec![32, 32], 2 + i * 10)?);
            block.attn.k_proj.load(packed(vec![16, 32], 3 + i * 10)?);
            block.attn.v_proj.load(packed(vec![16, 32], 4 + i * 10)?);
            block.attn.o_proj.load(packed(vec![32, 32], 5 + i * 10)?);
            if let Some(dense) = &mut block.dense {
                dense.gate.load(packed(vec![32, 32], 6)?);
                dense.up.load(packed(vec![32, 32], 7)?);
                dense.down.load(packed(vec![32, 32], 8)?);
            }
            if let Some(moe) = &mut block.moe {
                moe.router.load(packed(vec![3, 32], 6 + i * 10)?);
                moe.load_experts(
                    packed(vec![3, 16, 32], 7 + i * 10)?,
                    packed(vec![3, 16, 32], 8 + i * 10)?,
                    packed(vec![3, 32, 16], 9 + i * 10)?,
                );
            }
        }
        Ok(model)
    }

    #[test]
    #[ignore = "requires CubeCL; generated three-block North model"]
    fn north_lora_full_model_backward_crosses_routed_moe() -> Result<()> {
        let device = Device::default();
        let mut model = tiny_model(&device)?;
        model.configure_lora(LoraConfig {
            rank: 4,
            last_blocks: 2,
            seed: 42,
        })?;
        let training_device = model.training_device();
        let ids = || {
            Tensor::<2, Int>::from_data(
                TensorData::new(vec![1i32, 2, 3, 4, 5], [1, 5]),
                &training_device,
            )
        };
        let baseline = model.next_token_loss(ids(), None)?;
        let mut gradients = baseline.backward();
        let factors = model.take_adapter_gradients(&mut gradients)?;
        assert_eq!(factors.len(), 8);
        let name = "blk.1.attn_v.lora_b";
        let analytic = factors[name].clone().to_data().try_to_vec::<f32>()?;
        let (index, &slope) = analytic
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .context("empty adapter gradient")?;
        ensure!(
            slope.is_finite() && slope.abs() > 1e-9,
            "earlier adapter has no gradient"
        );
        let original: BTreeMap<_, _> = model.adapter_weights().into_iter().collect();
        let mut losses = Vec::new();
        for sign in [-1f32, 1.] {
            let mut modified = original.clone();
            let weight = &original[name];
            let mut bytes = weight.gguf_bytes()?;
            bytes[index * 4..index * 4 + 4].copy_from_slice(&(sign * 0.01).to_le_bytes());
            modified.insert(
                name.into(),
                PackedWeight::from_gguf(&bytes, Shape::new(weight.shape()), 0, &device)?
                    .require_grad(),
            );
            model.replace_adapters(modified)?;
            losses.push(
                model
                    .next_token_loss(ids(), None)?
                    .try_into_scalar::<f32>()?,
            );
        }
        model.replace_adapters(original)?;
        let numerical = (losses[1] - losses[0]) / 0.02;
        ensure!(
            (numerical - slope).abs() < 0.05 * slope.abs() + 1e-5,
            "full-model routed gradient mismatch: analytic={slope}, numerical={numerical}"
        );
        let dir = tempfile::tempdir()?;
        let checkpoint = dir.path().join("north-lora.gguf");
        // Apply the same full-model gradients and verify all adapter shapes.
        let step = model.apply_adapter_gradients(factors, 0.01, 1.)?;
        ensure!(
            step.gradient_norm > 0. && step.changed_values > 0,
            "no adapter update"
        );
        model.save_adapter(&checkpoint)?;
        let trained = model
            .next_token_loss(ids(), None)?
            .try_into_scalar::<f32>()?;
        let mut restored = tiny_model(&device)?;
        restored.configure_lora(LoraConfig {
            rank: 4,
            last_blocks: 2,
            seed: 42,
        })?;
        restored.load_adapter(&checkpoint)?;
        let restored_ids = Tensor::<2, Int>::from_data(
            TensorData::new(vec![1i32, 2, 3, 4, 5], [1, 5]),
            &restored.training_device(),
        );
        let round_trip = restored
            .next_token_loss(restored_ids, None)?
            .try_into_scalar::<f32>()?;
        ensure!(
            (trained - round_trip).abs() < 1e-6,
            "North adapter round trip changed loss"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires CubeCL; generated three-block North model"]
    fn north_lora_long_sequence_matches_base_inference() -> Result<()> {
        let device = Device::default();
        let base = tiny_model(&device)?;
        let mut adapted = tiny_model(&device)?;
        adapted.configure_lora(LoraConfig {
            rank: 4,
            last_blocks: 2,
            seed: 42,
        })?;
        let tokens: Vec<i32> = (0..96).map(|index| (index % 31 + 1) as i32).collect();
        let input = Tensor::<2, Int>::from_data(TensorData::new(tokens, [1, 96]), &device);
        let reference = base.forward(input.clone(), &device);
        let trained_path = adapted.training_logits(input)?;
        let expected = reference.to_data().try_to_vec::<f32>()?;
        let actual = trained_path.to_data().try_to_vec::<f32>()?;
        ensure!(expected.len() == actual.len(), "logit count changed");
        let largest_error = expected
            .iter()
            .zip(actual.iter())
            .map(|(expected, actual)| (expected - actual).abs())
            .fold(0f32, f32::max);
        ensure!(
            largest_error.is_finite() && largest_error < 1e-3,
            "long-context routed logits differ from base inference: {largest_error}"
        );
        Ok(())
    }
}
