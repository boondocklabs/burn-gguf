//! Qwen2/Qwen2.5 dense text backbone, using the engine's native packed GGUF kernels.
//! This initial representation path leaves the backbone frozen. In particular,
//! Q4_K/Q6_K checkpoint writeback is not supported by the current SGD updater.
mod lora;

use crate::{
    loader::GgufLoader,
    model::{Model, ModelInfo, training::Lora},
    packed::{PackedEmbedding, PackedLinear},
};
use burn::{
    module::Param,
    nn::RmsNorm,
    tensor::{Bool, Device, Int, Tensor, TensorData, activation},
};

#[derive(Clone, Debug)]
pub struct Qwen2Config {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary: usize,
    pub context: usize,
    pub epsilon: f64,
    pub rope_base: f64,
}
impl Qwen2Config {
    pub fn from_gguf(loader: &GgufLoader) -> anyhow::Result<Self> {
        let m = loader.model().metadata();
        anyhow::ensure!(
            m.get("general.architecture").and_then(|v| v.as_str()) == Some("qwen2"),
            "expected qwen2 GGUF (Qwen2/Qwen2.5)"
        );
        let n = |key: &str| -> anyhow::Result<usize> {
            Ok(m.get(&format!("qwen2.{key}"))
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow::anyhow!("missing qwen2.{key}"))?
                .try_into()?)
        };
        let f = |key: &str| -> anyhow::Result<f64> {
            m.get(&format!("qwen2.{key}"))
                .and_then(|v| v.as_f64())
                .ok_or_else(|| anyhow::anyhow!("missing qwen2.{key}"))
        };
        let hidden = n("embedding_length")?;
        let heads = n("attention.head_count")?;
        anyhow::ensure!(
            heads > 0 && hidden > 0 && hidden % heads == 0,
            "invalid Qwen2 head dimensions"
        );
        let c = Self {
            hidden,
            heads,
            vocab: loader.tensor_info("token_embd.weight")?.shape[1].try_into()?,
            layers: n("block_count")?,
            intermediate: n("feed_forward_length")?,
            kv_heads: n("attention.head_count_kv")?,
            head_dim: hidden / heads,
            rotary: if m.contains_key("qwen2.rope.dimension_count") {
                n("rope.dimension_count")?
            } else {
                hidden / heads
            },
            context: n("context_length")?,
            epsilon: f("attention.layer_norm_rms_epsilon")?,
            rope_base: f("rope.freq_base")?,
        };
        anyhow::ensure!(
            c.layers > 0
                && c.intermediate > 0
                && c.vocab > 0
                && c.context > 0
                && c.kv_heads > 0
                && c.heads % c.kv_heads == 0
                && c.rotary > 0
                && c.rotary % 2 == 0
                && c.rotary <= c.head_dim
                && c.epsilon.is_finite()
                && c.epsilon > 0.
                && c.rope_base.is_finite()
                && c.rope_base > 0.,
            "invalid Qwen2 configuration"
        );
        Ok(c)
    }
}
#[derive(Clone)]
struct Projection {
    weight: PackedLinear,
    bias: Option<Tensor<1>>,
    lora: Option<Lora>,
}
impl Projection {
    fn load(
        loader: &GgufLoader,
        stem: &str,
        input: usize,
        output: usize,
        bias: bool,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let weight = loader.tensor_gpu(&format!("{stem}.weight"), device)?;
        anyhow::ensure!(
            weight.shape() == [1, output, input],
            "invalid {stem} dimensions"
        );
        let mut layer = PackedLinear::new(input, output);
        layer.load(weight);
        let bias = if bias {
            let data = loader.tensor(&format!("{stem}.bias"))?;
            anyhow::ensure!(data.shape().as_slice() == [output], "invalid {stem} bias");
            Some(Tensor::from_data(data, device))
        } else {
            None
        };
        Ok(Self {
            weight: layer,
            bias,
            lora: None,
        })
    }
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let y = self.weight.forward(x.clone());
        let y = match &self.lora {
            Some(adapter) => y + adapter.forward(x),
            None => y,
        };
        match &self.bias {
            Some(b) => y + b.clone().unsqueeze::<3>(),
            None => y,
        }
    }
}
#[derive(Clone)]
struct Block {
    norm: RmsNorm,
    post_norm: RmsNorm,
    q: Projection,
    k: Projection,
    v: Projection,
    out: Projection,
    gate: Projection,
    up: Projection,
    down: Projection,
}
#[derive(Clone)]
pub struct Qwen2 {
    pub cfg: Qwen2Config,
    embedding: PackedEmbedding,
    blocks: Vec<Block>,
    norm: RmsNorm,
    head: PackedLinear,
    trace: Option<std::path::PathBuf>,
}
fn norm(
    loader: &GgufLoader,
    name: &str,
    c: &Qwen2Config,
    device: &Device,
) -> anyhow::Result<RmsNorm> {
    let data = loader.tensor(name)?;
    anyhow::ensure!(data.shape().as_slice() == [c.hidden], "invalid {name}");
    Ok(RmsNorm {
        gamma: Param::from_tensor(Tensor::from_data(data, device)),
        epsilon: c.epsilon,
    })
}
impl Model for Qwen2 {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            architecture: "qwen2",
            context: self.cfg.context,
            vocab: self.cfg.vocab,
        }
    }
}

impl Qwen2 {
    pub fn load(loader: &GgufLoader, cfg: Qwen2Config, device: &Device) -> anyhow::Result<Self> {
        let device = device.clone().without_autodiff();
        let mut embedding = PackedEmbedding::new(cfg.vocab, cfg.hidden);
        embedding.load(loader.tensor_gpu("token_embd.weight", &device)?);
        let mut head = PackedLinear::new(cfg.hidden, cfg.vocab);
        let head_weight = if loader.tensor_info("output.weight").is_ok() {
            loader.tensor_gpu("output.weight", &device)?
        } else {
            embedding.weight.as_ref().unwrap().clone()
        };
        anyhow::ensure!(
            head_weight.shape() == [1, cfg.vocab, cfg.hidden],
            "invalid output dimensions"
        );
        head.load(head_weight);
        let mut blocks = Vec::new();
        for i in 0..cfg.layers {
            let p = |name: &str, input, output, bias| {
                Projection::load(
                    loader,
                    &format!("blk.{i}.{name}"),
                    input,
                    output,
                    bias,
                    &device,
                )
            };
            blocks.push(Block {
                norm: norm(loader, &format!("blk.{i}.attn_norm.weight"), &cfg, &device)?,
                post_norm: norm(loader, &format!("blk.{i}.ffn_norm.weight"), &cfg, &device)?,
                q: p("attn_q", cfg.hidden, cfg.heads * cfg.head_dim, true)?,
                k: p("attn_k", cfg.hidden, cfg.kv_heads * cfg.head_dim, true)?,
                v: p("attn_v", cfg.hidden, cfg.kv_heads * cfg.head_dim, true)?,
                out: p("attn_output", cfg.hidden, cfg.hidden, false)?,
                gate: p("ffn_gate", cfg.hidden, cfg.intermediate, false)?,
                up: p("ffn_up", cfg.hidden, cfg.intermediate, false)?,
                down: p("ffn_down", cfg.intermediate, cfg.hidden, false)?,
            });
        }
        let norm = norm(loader, "output_norm.weight", &cfg, &device)?;
        Ok(Self {
            cfg,
            embedding,
            blocks,
            norm,
            head,
            trace: None,
        })
    }
    /// Opt-in diagnostic trace. Tensor readbacks are disabled by default.
    pub fn set_trace_directory(&mut self, path: std::path::PathBuf) -> std::io::Result<()> {
        std::fs::create_dir_all(&path)?;
        self.trace = Some(path);
        Ok(())
    }
    fn trace<const D: usize>(&self, name: &str, tensor: &Tensor<D>) {
        if let Some(dir) = &self.trace {
            let data = tensor
                .clone()
                .to_data()
                .try_to_vec::<f32>()
                .expect("F32 trace");
            std::fs::write(
                dir.join(format!("{name}.f32")),
                data.iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("write trace");
        }
    }
    /// Full-context representation extraction; no decoding cache is retained.
    pub fn hidden(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        self.hidden_from_prefix(self.prefix(ids, 0), 0)
    }
    /// Frozen prefix activations may be cached while adapters in later blocks train.
    pub fn prefix(&self, ids: Tensor<2, Int>, stop: usize) -> Tensor<3> {
        let [batch, seq] = ids.dims();
        assert!(batch > 0 && seq > 0 && seq <= self.cfg.context && stop <= self.cfg.layers);
        let x = self.embedding.forward(ids.without_autodiff());
        self.trace("inp_embd", &x);
        self.run_blocks(x, 0..stop)
    }
    pub fn hidden_from_prefix(&self, x: Tensor<3>, start: usize) -> Tensor<3> {
        assert!(start <= self.cfg.layers);
        let x = self.run_blocks(x, start..self.cfg.layers);
        let x = self.norm.forward(x);
        self.trace("result_norm", &x);
        x
    }
    fn run_blocks(&self, mut x: Tensor<3>, range: std::ops::Range<usize>) -> Tensor<3> {
        let [batch, seq, width] = x.dims();
        assert!(batch > 0 && seq > 0 && seq <= self.cfg.context && width == self.cfg.hidden);
        let c = &self.cfg;
        for i in range {
            let b = &self.blocks[i];
            let input = b.norm.forward(x.clone());
            let qraw = b.q.forward(input.clone());
            let kraw = b.k.forward(input.clone());
            let vraw = b.v.forward(input.clone());
            let q = rope(qraw.clone(), c.heads, c);
            let k = rope(kraw.clone(), c.kv_heads, c);
            if i == 0 {
                self.trace("attn_norm-0", &input);
                self.trace("qraw-0", &qraw);
                self.trace("kraw-0", &kraw);
                self.trace("vraw-0", &vraw);
                self.trace("Qcur-0", &q);
                self.trace("Kcur-0", &k);
            }
            let q = q
                .reshape([batch, seq, c.kv_heads, c.heads / c.kv_heads, c.head_dim])
                .permute([0, 2, 3, 1, 4]);
            let k = k
                .reshape([batch, seq, c.kv_heads, c.head_dim])
                .permute([0, 2, 3, 1])
                .reshape([batch, c.kv_heads, 1, c.head_dim, seq]);
            let scores = q.matmul(k) / (c.head_dim as f64).sqrt();
            let mask: Vec<bool> = (0..seq)
                .flat_map(|i| (0..seq).map(move |j| j > i))
                .collect();
            let mask =
                Tensor::<2, Bool>::from_data(TensorData::new(mask, [seq, seq]), &scores.device())
                    .reshape([1, 1, 1, seq, seq]);
            let p = activation::softmax(scores.mask_fill(mask, f32::NEG_INFINITY), 4);
            let v = vraw
                .reshape([batch, seq, c.kv_heads, c.head_dim])
                .permute([0, 2, 1, 3])
                .reshape([batch, c.kv_heads, 1, seq, c.head_dim]);
            let context = p
                .matmul(v)
                .reshape([batch, c.heads, seq, c.head_dim])
                .permute([0, 2, 1, 3])
                .reshape([batch, seq, c.hidden]);
            let attention = b.out.forward(context.clone());
            x = x + attention.clone();
            let n = b.post_norm.forward(x.clone());
            let gate = b.gate.forward(n.clone());
            let up = b.up.forward(n.clone());
            let act = activation::silu(gate.clone()) * up.clone();
            let down = b.down.forward(act.clone());
            if i == 0 {
                self.trace("context-0", &context);
                self.trace("attn_out-0", &attention);
                self.trace("ffn_inp-0", &x);
                self.trace("ffn_norm-0", &n);
                self.trace("gate-0", &gate);
                self.trace("up-0", &up);
                self.trace("act-0", &act);
                self.trace("ffn_out-0", &down);
            }
            x = x + down;
            self.trace(&format!("l_out-{i}"), &x);
        }
        x
    }
    pub fn logits(&self, hidden: Tensor<3>) -> Tensor<3> {
        self.head.forward(hidden)
    }
}
fn rope(x: Tensor<3>, heads: usize, c: &Qwen2Config) -> Tensor<3> {
    let [batch, seq, _] = x.dims();
    let half = c.rotary / 2;
    let mut cos = Vec::with_capacity(seq * half);
    let mut sin = Vec::with_capacity(seq * half);
    for t in 0..seq {
        for j in 0..half {
            let angle = t as f64 / c.rope_base.powf(2. * j as f64 / c.rotary as f64);
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    let device = x.device();
    let cos = Tensor::<4>::from_data(TensorData::new(cos, [1, seq, 1, half]), &device);
    let sin = Tensor::<4>::from_data(TensorData::new(sin, [1, seq, 1, half]), &device);
    let x = x.reshape([batch, seq, heads, c.head_dim]);
    let a = x.clone().slice([0..batch, 0..seq, 0..heads, 0..half]);
    let b = x
        .clone()
        .slice([0..batch, 0..seq, 0..heads, half..c.rotary]);
    let mut parts = vec![
        a.clone() * cos.clone() - b.clone() * sin.clone(),
        a * sin + b * cos,
    ];
    if c.rotary < c.head_dim {
        parts.push(x.slice([0..batch, 0..seq, 0..heads, c.rotary..c.head_dim]));
    }
    Tensor::cat(parts, 3).reshape([batch, seq, heads * c.head_dim])
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf_rs::writer::{GGUFWriter, TensorInfo};
    #[test]
    fn config_accepts_qwen25_metadata_without_explicit_rotary_dimension() -> anyhow::Result<()> {
        let path = std::env::temp_dir().join(format!("qwen2-config-{}.gguf", std::process::id()));
        let mut writer = GGUFWriter::new(&path, 3)?;
        writer.add_metadata("general.architecture", "qwen2");
        for (key, value) in [
            ("embedding_length", 32u32),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("block_count", 1),
            ("feed_forward_length", 64),
            ("context_length", 64),
        ] {
            writer.add_metadata_u32(&format!("qwen2.{key}"), value);
        }
        writer.add_metadata_f32("qwen2.rope.freq_base", 1_000_000f32);
        writer.add_metadata_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f32);
        writer.add_tensor(TensorInfo {
            name: "token_embd.weight".into(),
            shape: vec![32, 16],
            dtype: 0,
        });
        writer.write()?;
        writer.write_tensor_data(0, &vec![0; 32 * 16 * 4])?;
        writer.finalize()?;
        let loader = GgufLoader::open(path.to_str().unwrap())?;
        let cfg = Qwen2Config::from_gguf(&loader)?;
        assert_eq!(
            (cfg.hidden, cfg.vocab, cfg.head_dim, cfg.rotary),
            (32, 16, 16, 16)
        );
        drop(loader);
        std::fs::remove_file(path)?;
        Ok(())
    }
}
