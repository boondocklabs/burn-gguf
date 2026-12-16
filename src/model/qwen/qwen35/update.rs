//! Direct packed SGD and GGUF checkpoint publication for the Qwen trainer.
use super::*;
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

#[derive(Debug)]
pub struct SgdStats {
    pub gradient_norm: f64,
    pub clip_factor: f64,
    pub changed_values: usize,
}

impl Qwen35 {
    /// Stochastic SGD for native Q8_0/F32 matrices. All proposed parameters are
    /// prepared before commit; an invalid update leaves the model unchanged.
    /// Gradients remain F32 and are not optimizer/master weights.
    pub fn sgd_step(
        &mut self,
        gradients: Qwen35Gradients,
        rate: f64,
        max_norm: f64,
        seed: u64,
    ) -> anyhow::Result<SgdStats> {
        anyhow::ensure!(
            rate.is_finite() && rate > 0.0 && max_norm.is_finite() && max_norm >= 0.0,
            "invalid SGD configuration"
        );
        let parameters = self.packed_parameters();
        anyhow::ensure!(
            parameters.len() == gradients.packed.len(),
            "packed gradient count mismatch"
        );
        let old_aux = self.auxiliary_values()?;
        anyhow::ensure!(
            old_aux.len() == gradients.auxiliary.len(),
            "auxiliary gradient count mismatch"
        );
        for (name, w) in &parameters {
            anyhow::ensure!(
                matches!(w.ggml_type(), 0 | 8),
                "SGD currently supports Q8_0/F32, not {} ({name})",
                w.ggml_type()
            );
            anyhow::ensure!(
                gradients
                    .packed
                    .get(name)
                    .is_some_and(|g| g.dims() == w.shape()),
                "gradient dimensions mismatch: {name}"
            );
        }
        for (name, values) in &old_aux {
            anyhow::ensure!(
                gradients
                    .auxiliary
                    .get(name)
                    .is_some_and(|g| g.dims() == [values.len()]),
                "auxiliary gradient mismatch: {name}"
            );
        }
        let mut squared = 0.0f64;
        for g in gradients.packed.values() {
            let n: f32 = g.clone().square().sum().into_scalar();
            squared += f64::from(n);
        }
        for g in gradients.auxiliary.values() {
            let n: f32 = g.clone().square().sum().into_scalar();
            squared += f64::from(n);
        }
        anyhow::ensure!(squared.is_finite(), "nonfinite gradient; no update applied");
        let gradient_norm = squared.sqrt();
        let clip_factor = if max_norm > 0.0 {
            (max_norm / (gradient_norm + 1e-12)).min(1.0)
        } else {
            1.0
        };
        let step = rate * clip_factor;
        let mut packed = BTreeMap::new();
        let mut changed_values = 0;
        for (i, (name, w)) in parameters.into_iter().enumerate() {
            let (updated, changed) = w.updated_sgd(
                gradients.packed[&name].clone(),
                step,
                seed.wrapping_add(i as u64),
            )?;
            changed_values += changed;
            packed.insert(name, updated);
        }
        let mut aux = BTreeMap::new();
        for (name, values) in old_aux {
            let g = gradients.auxiliary[&name]
                .clone()
                .to_data()
                .try_to_vec::<f32>()?;
            let updated = values
                .iter()
                .zip(g)
                .map(|(&v, g)| (f64::from(v) - step * f64::from(g)) as f32)
                .collect::<Vec<_>>();
            anyhow::ensure!(
                updated.iter().all(|v| v.is_finite()),
                "auxiliary update overflow: {name}"
            );
            if name.ends_with(".ssm_a") {
                anyhow::ensure!(
                    updated.iter().all(|v| *v < 0.0),
                    "SSM decay update must stay negative: {name}"
                );
            }
            changed_values += values
                .iter()
                .zip(&updated)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            aux.insert(name, updated);
        }
        self.embedding.weight = Some(packed.remove("token_embd.weight").unwrap());
        if self.tied_head {
            self.head.weight = self.embedding.weight.clone();
        } else {
            self.head.weight = Some(packed.remove("output.weight").unwrap());
        }
        let device = self.norm.gamma.val().device().autodiff();
        let set_norm = |n: &mut RmsNorm, name: &str, aux: &mut BTreeMap<String, Vec<f32>>| {
            n.gamma = Param::from_tensor(
                Tensor::from_data(aux.remove(name).unwrap().as_slice(), &device).require_grad(),
            );
        };
        set_norm(&mut self.norm, "output_norm.weight", &mut aux);
        for (i, b) in self.layers.iter_mut().enumerate() {
            set_norm(&mut b.norm, &format!("blk.{i}.attn_norm.weight"), &mut aux);
            set_norm(
                &mut b.post_norm,
                &format!("blk.{i}.post_attention_norm.weight"),
                &mut aux,
            );
            let mut set = |name: &str, m: &mut PackedLinear| {
                m.weight = Some(packed.remove(&format!("blk.{i}.{name}.weight")).unwrap());
            };
            for (name, m) in [
                ("ffn_gate", &mut b.gate),
                ("ffn_up", &mut b.up),
                ("ffn_down", &mut b.down),
            ] {
                set(name, m);
            }
            match &mut b.attention {
                Attention::Full(a) => {
                    for (name, m) in [
                        ("attn_q", &mut a.qg),
                        ("attn_k", &mut a.k),
                        ("attn_v", &mut a.v),
                        ("attn_output", &mut a.out),
                    ] {
                        set(name, m);
                    }
                    set_norm(
                        &mut a.q_norm,
                        &format!("blk.{i}.attn_q_norm.weight"),
                        &mut aux,
                    );
                    set_norm(
                        &mut a.k_norm,
                        &format!("blk.{i}.attn_k_norm.weight"),
                        &mut aux,
                    );
                }
                Attention::Linear(a) => {
                    for (name, m) in [
                        ("attn_qkv", &mut a.qkv),
                        ("attn_gate", &mut a.z),
                        ("ssm_alpha", &mut a.alpha),
                        ("ssm_beta", &mut a.beta),
                        ("ssm_out", &mut a.out),
                    ] {
                        set(name, m);
                    }
                    set_norm(&mut a.norm, &format!("blk.{i}.ssm_norm.weight"), &mut aux);
                    a.a = Tensor::from_data(
                        aux.remove(&format!("blk.{i}.ssm_a")).unwrap().as_slice(),
                        &device,
                    )
                    .require_grad();
                    a.bias = Tensor::from_data(
                        aux.remove(&format!("blk.{i}.ssm_dt.bias"))
                            .unwrap()
                            .as_slice(),
                        &device,
                    )
                    .require_grad();
                    a.conv = Tensor::from_data(
                        burn::tensor::TensorData::new(
                            aux.remove(&format!("blk.{i}.ssm_conv1d.weight")).unwrap(),
                            a.conv.dims(),
                        ),
                        &device,
                    )
                    .require_grad();
                }
            }
        }
        Ok(SgdStats {
            gradient_norm,
            clip_factor,
            changed_values,
        })
    }

    fn auxiliary_values(&self) -> anyhow::Result<BTreeMap<String, Vec<f32>>> {
        let mut values = BTreeMap::new();
        macro_rules! add {
            ($name:expr,$value:expr) => {
                values.insert($name, $value.to_data().try_to_vec::<f32>()?);
            };
        }
        add!("output_norm.weight".into(), self.norm.gamma.val());
        for (i, b) in self.layers.iter().enumerate() {
            add!(format!("blk.{i}.attn_norm.weight"), b.norm.gamma.val());
            add!(
                format!("blk.{i}.post_attention_norm.weight"),
                b.post_norm.gamma.val()
            );
            match &b.attention {
                Attention::Full(a) => {
                    add!(format!("blk.{i}.attn_q_norm.weight"), a.q_norm.gamma.val());
                    add!(format!("blk.{i}.attn_k_norm.weight"), a.k_norm.gamma.val());
                }
                Attention::Linear(a) => {
                    add!(format!("blk.{i}.ssm_norm.weight"), a.norm.gamma.val());
                    add!(format!("blk.{i}.ssm_a"), a.a.clone());
                    add!(format!("blk.{i}.ssm_dt.bias"), a.bias.clone());
                    add!(format!("blk.{i}.ssm_conv1d.weight"), a.conv.clone());
                }
            }
        }
        Ok(values)
    }

    /// Preserve the source GGUF metadata/layout and replace native tensor bytes.
    /// Publishes a new file only after every tensor has been checked and written.
    pub fn save_gguf(&self, template: &Path, output: &Path) -> anyhow::Result<()> {
        anyhow::ensure!(!output.exists(), "output already exists");
        let source = GgufLoader::open(
            template
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("template path must be UTF-8"))?,
        )?;
        let mut config = Qwen35Config::from_gguf(&source)?;
        config.kv_f16 = self.cfg.kv_f16;
        config.q8_activations = self.cfg.q8_activations;
        anyhow::ensure!(config == self.cfg, "template model configuration differs");
        let packed = self.packed_parameters();
        let auxiliary = self.auxiliary_values()?;
        anyhow::ensure!(
            packed.len() + auxiliary.len() == source.model().tensors().len(),
            "template has unbound tensors"
        );
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let pending = output.with_extension(format!(
            "gguf-partial-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&pending)?;
        struct Pending(PathBuf);
        impl Drop for Pending {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _pending = Pending(pending.clone());
        std::io::copy(&mut File::open(template)?, &mut file)?;
        let mut write = |name: &str, bytes: &[u8]| -> anyhow::Result<()> {
            let tensor = source.tensor_info(name)?;
            anyhow::ensure!(
                source.tensor_bytes(tensor)?.len() == bytes.len(),
                "template byte count mismatch: {name}"
            );
            let offset = source
                .model()
                .data_offset()
                .checked_add(tensor.offset)
                .ok_or_else(|| anyhow::anyhow!("tensor offset overflow"))?;
            file.seek(SeekFrom::Start(offset))?;
            file.write_all(bytes)?;
            Ok(())
        };
        for (name, w) in packed {
            anyhow::ensure!(
                source.tensor_info(&name)?.kind == w.ggml_type(),
                "template quant type mismatch: {name}"
            );
            write(&name, &w.gguf_bytes()?)?;
        }
        for (name, values) in auxiliary {
            let kind = source.tensor_info(&name)?.kind;
            let bytes = match kind {
                0 => values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
                1 => values
                    .iter()
                    .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                    .collect::<Vec<_>>(),
                _ => anyhow::bail!("unsupported auxiliary GGML type {kind}: {name}"),
            };
            write(&name, &bytes)?;
        }
        file.sync_all()?;
        std::fs::hard_link(&pending, output)?;
        Ok(())
    }
}
