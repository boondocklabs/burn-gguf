//! Text-only Qwen3.5 dense decoder with native packed GGUF projections.
use crate::{
    kernel::attention,
    loader::GgufLoader,
    model::{Model, ModelInfo, decoder},
    packed::{PackedEmbedding, PackedLinear},
};
use burn::{
    module::Param,
    nn::RmsNorm,
    tensor::{Device, FloatDType, Int, Tensor, activation},
};
pub(in crate::model) mod kernel;
mod training;
pub use training::Qwen35Gradients;
mod update;
pub use update::SgdStats;

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use cubecl::config::RuntimeConfig;
    #[test]
    #[ignore = "requires CubeCL and QWEN35_GGUF"]
    fn qwen35_batched_prefill_matches_incremental_and_snapshots() {
        let mut runtime =
            cubecl::config::CubeClRuntimeConfig::from_current_dir().override_from_env();
        runtime.compilation.cache = true;
        // Other CubeCL tests may already have initialized the process-wide
        // runtime. Keep their configuration instead of resetting the singleton.
        cubecl::config::CubeClRuntimeConfig::try_set(runtime);
        let loader = GgufLoader::open(&std::env::var("QWEN35_GGUF").unwrap()).unwrap();
        let mut cfg = Qwen35Config::from_gguf(&loader).unwrap();
        cfg.kv_f16 = false;
        let device = Device::default();
        let model = Qwen35::load(&loader, cfg, &device).unwrap();
        let seed = [727i32, 884, 2784, 11, 292, 1590, 198, 262, 460];
        let ids = (0..49).map(|i| seed[i % seed.len()]).collect::<Vec<_>>();
        let mut whole = model.new_cache();
        let expected = model
            .forward_cached(
                Tensor::from_data(TensorData::new(ids.clone(), [1, ids.len()]), &device),
                &device,
                &mut whole,
            )
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let mut split = model.new_cache();
        let mut actual = Vec::new();
        for id in &ids {
            actual = model
                .forward_cached(Tensor::from_data([[*id]], &device), &device, &mut split)
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
        }
        let max = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        let rmse = (actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
            .sum::<f64>()
            / actual.len() as f64)
            .sqrt();
        // Batched projections use four-row reductions and matrix attention;
        // incremental decoding uses packet GEMV/native attention. Compare
        // relative error after the complete 32-layer recurrence.
        let reference_rms = (expected.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()
            / expected.len() as f64)
            .sqrt();
        let reference_max = expected.iter().map(|v| v.abs()).fold(0.0, f32::max);
        eprintln!(
            "Qwen full/incremental: max {max}, RMSE {rmse}, relative RMSE {}",
            rmse / reference_rms
        );
        assert!(max < 0.001 * (1.0 + reference_max) && rmse < 0.001 * reference_rms);
        let best = |x: &[f32]| {
            x.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        assert_eq!(best(&actual), best(&expected));
        assert_eq!(whole.position, 49);
        assert_eq!(split.position, 49);
        let snapshot = whole.clone();
        let mut branch = whole.clone();
        let snapshot_data = snapshot
            .layers
            .iter()
            .map(|layer| match layer.as_ref().unwrap() {
                LayerCache::Linear { history, state } => (
                    history.clone().to_data().try_to_vec::<f32>().unwrap(),
                    state.clone().to_data().try_to_vec::<f32>().unwrap(),
                ),
                LayerCache::Full { k, v, .. } => (
                    k.clone().to_data().try_to_vec::<f32>().unwrap(),
                    v.clone().to_data().try_to_vec::<f32>().unwrap(),
                ),
            })
            .collect::<Vec<_>>();
        let input = || Tensor::<2, Int>::from_data([[265i32]], &device);
        let first = model
            .forward_cached(input(), &device, &mut whole)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (i, (layer, (old_a, old_b))) in snapshot.layers.iter().zip(&snapshot_data).enumerate() {
            let (a, b) = match layer.as_ref().unwrap() {
                LayerCache::Linear { history, state } => (
                    history.clone().to_data().try_to_vec::<f32>().unwrap(),
                    state.clone().to_data().try_to_vec::<f32>().unwrap(),
                ),
                LayerCache::Full { k, v, .. } => (
                    k.clone().to_data().try_to_vec::<f32>().unwrap(),
                    v.clone().to_data().try_to_vec::<f32>().unwrap(),
                ),
            };
            let max = |x: &[f32], y: &[f32]| {
                x.iter()
                    .zip(y)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max)
            };
            assert!(
                max(&a, old_a) == 0.0 && max(&b, old_b) == 0.0,
                "snapshot layer {i} changed"
            );
        }
        let second = model
            .forward_cached(input(), &device, &mut branch)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let error = first
            .iter()
            .zip(&second)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        eprintln!("cache snapshot logit error {error}");
        assert!(error < 2e-4, "cache snapshot logit error {error}");
        assert_eq!(snapshot.position, 49);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35Config {
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub state_dim: usize,
    pub conv_width: usize,
    pub full_interval: usize,
    pub context: usize,
    pub epsilon: f64,
    pub rope_base: f64,
    pub kv_f16: bool,
    pub q8_activations: bool,
}
impl Qwen35Config {
    pub fn from_gguf(loader: &GgufLoader) -> anyhow::Result<Self> {
        let m = loader.model().metadata();
        anyhow::ensure!(
            m.get("general.architecture").and_then(|v| v.as_str()) == Some("qwen35"),
            "expected dense qwen35 GGUF"
        );
        let n = |k: &str| -> anyhow::Result<usize> {
            Ok(m.get(&format!("qwen35.{k}"))
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow::anyhow!("missing qwen35.{k}"))? as usize)
        };
        let f = |k: &str| -> anyhow::Result<f64> {
            m.get(&format!("qwen35.{k}"))
                .and_then(|v| v.as_f64())
                .ok_or_else(|| anyhow::anyhow!("missing qwen35.{k}"))
        };
        let c = Self {
            hidden: n("embedding_length")?,
            vocab: loader.tensor_info("token_embd.weight")?.shape[1] as usize,
            layers: n("block_count")?,
            intermediate: n("feed_forward_length")?,
            heads: n("attention.head_count")?,
            kv_heads: n("attention.head_count_kv")?,
            head_dim: n("attention.key_length")?,
            rotary: n("rope.dimension_count")?,
            key_heads: n("ssm.group_count")?,
            value_heads: n("ssm.time_step_rank")?,
            state_dim: n("ssm.state_size")?,
            conv_width: n("ssm.conv_kernel")?,
            full_interval: n("full_attention_interval")?,
            context: n("context_length")?,
            epsilon: f("attention.layer_norm_rms_epsilon")?,
            rope_base: f("rope.freq_base")?,
            kv_f16: true,
            q8_activations: false,
        };
        anyhow::ensure!(
            c.hidden > 0
                && c.layers > 0
                && c.full_interval > 0
                && c.kv_heads > 0
                && c.heads % c.kv_heads == 0
                && c.head_dim <= 256
                && c.head_dim > 0,
            "unsupported Qwen attention dimensions"
        );
        anyhow::ensure!(
            c.key_heads > 0
                && c.value_heads % c.key_heads == 0
                && c.state_dim > 0
                && c.state_dim <= 256
                && c.state_dim % 32 == 0
                && (2..=16).contains(&c.conv_width),
            "unsupported Qwen delta-net dimensions"
        );
        anyhow::ensure!(
            c.rotary > 0
                && c.rotary % 2 == 0
                && c.rotary <= c.head_dim
                && c.epsilon > 0.0
                && c.rope_base > 0.0,
            "invalid Qwen normalization/RoPE configuration"
        );
        anyhow::ensure!(
            n("ssm.inner_size")? == c.value_heads * c.state_dim,
            "inconsistent Qwen recurrent inner size"
        );
        Ok(c)
    }
}
fn norm(
    loader: &GgufLoader,
    name: &str,
    size: usize,
    eps: f64,
    device: &Device,
) -> anyhow::Result<RmsNorm> {
    let data = loader.tensor(name)?;
    anyhow::ensure!(data.shape().as_slice() == [size], "invalid {name} shape");
    Ok(RmsNorm {
        gamma: Param::from_tensor(Tensor::<1>::from_data(data, device)),
        epsilon: eps,
    })
}
fn linear(
    loader: &GgufLoader,
    name: &str,
    input: usize,
    output: usize,
    cfg: &Qwen35Config,
    device: &Device,
) -> anyhow::Result<PackedLinear> {
    let weight = loader
        .tensor_gpu(name, device)?
        .with_q8_activations(cfg.q8_activations);
    anyhow::ensure!(
        weight.shape() == [1, output, input],
        "invalid {name} projection shape"
    );
    let mut layer = PackedLinear::new(input, output);
    layer.load(weight);
    Ok(layer)
}
#[derive(Clone, Debug)]
struct LinearAttention {
    qkv: PackedLinear,
    z: PackedLinear,
    alpha: PackedLinear,
    beta: PackedLinear,
    out: PackedLinear,
    conv: Tensor<2>,
    a: Tensor<1>,
    bias: Tensor<1>,
    norm: RmsNorm,
}
#[derive(Clone, Debug)]
struct FullAttention {
    qg: PackedLinear,
    k: PackedLinear,
    v: PackedLinear,
    out: PackedLinear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
}
#[derive(Clone, Debug)]
enum Attention {
    Linear(LinearAttention),
    Full(FullAttention),
}
#[derive(Clone, Debug)]
struct Block {
    norm: RmsNorm,
    post_norm: RmsNorm,
    attention: Attention,
    gate: PackedLinear,
    up: PackedLinear,
    down: PackedLinear,
}
#[derive(Clone, Debug)]
enum LayerCache {
    Linear {
        history: Tensor<2>,
        state: Tensor<3>,
    },
    Full {
        k: Tensor<4>,
        v: Tensor<4>,
        capacity: usize,
    },
}
#[derive(Clone, Debug)]
pub struct Qwen35Cache {
    pub position: usize,
    layers: Vec<Option<LayerCache>>,
}
#[derive(Clone, Debug)]
pub struct Qwen35 {
    pub cfg: Qwen35Config,
    embedding: PackedEmbedding,
    layers: Vec<Block>,
    norm: RmsNorm,
    head: PackedLinear,
    tied_head: bool,
    trace: Option<std::path::PathBuf>,
}
impl Model for Qwen35 {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            architecture: <Self as decoder::DecoderModel>::ARCHITECTURE,
            context: self.cfg.context,
            vocab: self.cfg.vocab,
        }
    }
}

impl decoder::DecoderModel for Qwen35 {
    const ARCHITECTURE: &'static str = "qwen35";
    type Cache = Qwen35Cache;

    fn load_decoder(
        loader: &GgufLoader,
        options: decoder::LoadOptions,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let mut cfg = Qwen35Config::from_gguf(loader)?;
        cfg.q8_activations = options.q8_activations;
        cfg.kv_f16 = options.kv_f16;
        Self::load(loader, cfg, device)
    }

    fn new_cache(&self) -> Self::Cache {
        Qwen35::new_cache(self)
    }

    fn cache_position(cache: &Self::Cache) -> usize {
        cache.position
    }

    fn append(&self, ids: Tensor<2, Int>, cache: &mut Self::Cache) -> anyhow::Result<Tensor<3>> {
        decoder::validate_chunk(&ids, cache.position, self.cfg.context)?;
        let device = ids.device();
        Ok(self.forward_cached(ids, &device, cache))
    }
}
impl Qwen35 {
    /// Borrow the loaded gate, up, and down projections for a decoder block.
    pub fn ffn_weights(&self, layer: usize) -> Option<[&crate::PackedWeight; 3]> {
        let block = self.layers.get(layer)?;
        Some([
            block.gate.weight.as_ref()?,
            block.up.weight.as_ref()?,
            block.down.weight.as_ref()?,
        ])
    }
    pub fn load(loader: &GgufLoader, cfg: Qwen35Config, device: &Device) -> anyhow::Result<Self> {
        Self::load_with_ffn_loader(loader, cfg, device, |_| loader)
    }

    /// Choose a packed FFN weight source per layer while loading the text decoder.
    pub fn load_with_ffn_loader<'a>(
        loader: &GgufLoader,
        cfg: Qwen35Config,
        device: &Device,
        ffn_loader: impl Fn(usize) -> &'a GgufLoader,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            crate::kernel::capabilities::row_plane(device)
                .is_some_and(|p| cfg.state_dim.is_multiple_of(p)),
            "Qwen3.5 needs a fixed CubeCL plane dividing the recurrent state dimension"
        );
        let mut embedding = PackedEmbedding::new(cfg.vocab, cfg.hidden);
        embedding.load(loader.tensor_gpu("token_embd.weight", device)?);
        let mut layers = Vec::new();
        for i in 0..cfg.layers {
            let p = format!("blk.{i}.");
            let ln = |name: &str, size| {
                norm(
                    loader,
                    &format!("{p}{name}.weight"),
                    size,
                    cfg.epsilon,
                    device,
                )
            };
            let mat = |name: &str, input, output| {
                linear(
                    loader,
                    &format!("{p}{name}.weight"),
                    input,
                    output,
                    &cfg,
                    device,
                )
            };
            let attention = if (i + 1) % cfg.full_interval == 0 {
                Attention::Full(FullAttention {
                    qg: mat("attn_q", cfg.hidden, 2 * cfg.heads * cfg.head_dim)?,
                    k: mat("attn_k", cfg.hidden, cfg.kv_heads * cfg.head_dim)?,
                    v: mat("attn_v", cfg.hidden, cfg.kv_heads * cfg.head_dim)?,
                    out: mat("attn_output", cfg.heads * cfg.head_dim, cfg.hidden)?,
                    q_norm: ln("attn_q_norm", cfg.head_dim)?,
                    k_norm: ln("attn_k_norm", cfg.head_dim)?,
                })
            } else {
                let channels = (2 * cfg.key_heads + cfg.value_heads) * cfg.state_dim;
                let conv = loader.tensor(&format!("{p}ssm_conv1d.weight"))?;
                anyhow::ensure!(
                    conv.shape().as_slice() == [channels, cfg.conv_width],
                    "invalid convolution dimensions at layer {i}"
                );
                let a = loader.tensor(&format!("{p}ssm_a"))?;
                let bias = loader.tensor(&format!("{p}ssm_dt.bias"))?;
                anyhow::ensure!(
                    a.shape().as_slice() == [cfg.value_heads]
                        && bias.shape().as_slice() == [cfg.value_heads],
                    "invalid recurrence parameters at layer {i}"
                );
                Attention::Linear(LinearAttention {
                    qkv: mat("attn_qkv", cfg.hidden, channels)?,
                    z: mat("attn_gate", cfg.hidden, cfg.value_heads * cfg.state_dim)?,
                    alpha: mat("ssm_alpha", cfg.hidden, cfg.value_heads)?,
                    beta: mat("ssm_beta", cfg.hidden, cfg.value_heads)?,
                    out: mat("ssm_out", cfg.value_heads * cfg.state_dim, cfg.hidden)?,
                    conv: Tensor::from_data(conv, device),
                    a: Tensor::from_data(a, device),
                    bias: Tensor::from_data(bias, device),
                    norm: ln("ssm_norm", cfg.state_dim)?,
                })
            };
            let ffn_source = ffn_loader(i);
            let ffn = |name: &str, input, output| {
                linear(
                    ffn_source,
                    &format!("{p}{name}.weight"),
                    input,
                    output,
                    &cfg,
                    device,
                )
            };
            layers.push(Block {
                norm: ln("attn_norm", cfg.hidden)?,
                post_norm: ln("post_attention_norm", cfg.hidden)?,
                attention,
                gate: ffn("ffn_gate", cfg.hidden, cfg.intermediate)?,
                up: ffn("ffn_up", cfg.hidden, cfg.intermediate)?,
                down: ffn("ffn_down", cfg.intermediate, cfg.hidden)?,
            });
        }
        let norm = norm(
            loader,
            "output_norm.weight",
            cfg.hidden,
            cfg.epsilon,
            device,
        )?;
        let head_name = if loader.tensor_info("output.weight").is_ok() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let tied_head = head_name == "token_embd.weight";
        let head = if tied_head {
            let mut head = PackedLinear::new(cfg.hidden, cfg.vocab);
            head.load(embedding.weight.as_ref().unwrap().clone());
            head
        } else {
            linear(loader, head_name, cfg.hidden, cfg.vocab, &cfg, device)?
        };
        Ok(Self {
            cfg,
            embedding,
            layers,
            norm,
            head,
            tied_head,
            trace: None,
        })
    }
    pub fn set_trace_directory(&mut self, path: std::path::PathBuf) -> std::io::Result<()> {
        std::fs::create_dir_all(&path)?;
        self.trace = Some(path);
        Ok(())
    }
    pub fn new_cache(&self) -> Qwen35Cache {
        Qwen35Cache {
            position: 0,
            layers: vec![None; self.cfg.layers],
        }
    }
    pub fn resident_matrix_bytes(&self) -> usize {
        let bytes = |p: &PackedLinear| p.weight.as_ref().unwrap().resident_bytes();
        self.embedding.weight.as_ref().unwrap().resident_bytes()
            + if self.tied_head { 0 } else { bytes(&self.head) }
            + self
                .layers
                .iter()
                .map(|b| {
                    bytes(&b.gate)
                        + bytes(&b.up)
                        + bytes(&b.down)
                        + match &b.attention {
                            Attention::Linear(a) => {
                                bytes(&a.qkv)
                                    + bytes(&a.z)
                                    + bytes(&a.alpha)
                                    + bytes(&a.beta)
                                    + bytes(&a.out)
                            }
                            Attention::Full(a) => {
                                bytes(&a.qg) + bytes(&a.k) + bytes(&a.v) + bytes(&a.out)
                            }
                        }
                })
                .sum::<usize>()
    }
    pub fn forward_cached(
        &self,
        ids: Tensor<2, Int>,
        device: &Device,
        cache: &mut Qwen35Cache,
    ) -> Tensor<3> {
        self.forward_cached_with_ffn(ids, device, cache, |_, _| None)
    }

    /// Supply an optional replacement FFN response for a normalized block input.
    pub fn forward_cached_with_ffn(
        &self,
        ids: Tensor<2, Int>,
        device: &Device,
        cache: &mut Qwen35Cache,
        mut replace: impl FnMut(usize, &Tensor<3>) -> Option<Tensor<3>>,
    ) -> Tensor<3> {
        let [batch, seq] = ids.dims();
        assert_eq!(batch, 1, "Qwen currently supports one sequence");
        assert!(seq > 0 && cache.position + seq <= self.cfg.context);
        assert_eq!(cache.layers.len(), self.layers.len());
        let c = &self.cfg;
        let mut x = self.embedding.forward(ids);
        for (index, (block, past)) in self.layers.iter().zip(&mut cache.layers).enumerate() {
            let input = block.norm.forward(x.clone());
            let attention = match &block.attention {
                Attention::Linear(a) => {
                    let channels = (2 * c.key_heads + c.value_heads) * c.state_dim;
                    let (history, state) = match past.take() {
                        Some(LayerCache::Linear { history, state }) => (history, state),
                        None => (
                            Tensor::zeros([channels, c.conv_width - 1], device),
                            Tensor::zeros([c.value_heads, c.state_dim, c.state_dim], device),
                        ),
                        _ => unreachable!(),
                    };
                    let qkv = a.qkv.forward(input.clone());
                    let z = a.z.forward(input.clone());
                    let alpha = a.alpha.forward(input.clone());
                    let beta = a.beta.forward(input);
                    let (qkv, history) = kernel::conv(qkv, a.conv.clone(), history);
                    let (core, state) = kernel::delta(
                        qkv,
                        alpha,
                        beta,
                        a.a.clone(),
                        a.bias.clone(),
                        state,
                        c.key_heads,
                        c.epsilon,
                    );
                    *past = Some(LayerCache::Linear { history, state });
                    let shape = [1, seq, c.value_heads, c.state_dim];
                    let gated =
                        a.norm.forward(core.reshape(shape)) * activation::silu(z.reshape(shape));
                    a.out
                        .forward(gated.reshape([1, seq, c.value_heads * c.state_dim]))
                }
                Attention::Full(a) => {
                    let qg =
                        a.qg.forward(input.clone())
                            .reshape([1, seq, c.heads, 2 * c.head_dim]);
                    let q = qg.clone().slice([0..1, 0..seq, 0..c.heads, 0..c.head_dim]);
                    let gate = qg
                        .slice([0..1, 0..seq, 0..c.heads, c.head_dim..2 * c.head_dim])
                        .reshape([1, seq, c.heads * c.head_dim]);
                    let q = a.q_norm.forward(q).reshape([1, seq, c.heads * c.head_dim]);
                    let k = a
                        .k_norm
                        .forward(
                            a.k.forward(input.clone())
                                .reshape([1, seq, c.kv_heads, c.head_dim]),
                        )
                        .reshape([1, seq, c.kv_heads * c.head_dim]);
                    let v = a.v.forward(input);
                    let position = cache.position;
                    let keys = position + seq;
                    let q = kernel::rope(q, c.heads, c.head_dim, c.rotary, position, c.rope_base);
                    let k =
                        kernel::rope(k, c.kv_heads, c.head_dim, c.rotary, position, c.rope_base);
                    let (mut old_k, mut old_v, mut capacity) = match past.take() {
                        Some(LayerCache::Full { k, v, capacity }) => (k, v, capacity),
                        None => {
                            let capacity = keys.next_power_of_two().max(256);
                            let dtype = if c.kv_f16 {
                                FloatDType::F16
                            } else {
                                FloatDType::F32
                            };
                            (
                                Tensor::<4>::zeros([1, c.kv_heads, capacity, c.head_dim], device)
                                    .cast(dtype),
                                Tensor::<4>::zeros([1, c.kv_heads, capacity, c.head_dim], device)
                                    .cast(dtype),
                                capacity,
                            )
                        }
                        _ => unreachable!(),
                    };
                    if keys > capacity {
                        capacity = keys.next_power_of_two();
                        (old_k, old_v) = attention::cache_resize(old_k, old_v, capacity, position);
                    }
                    let (k, v) = attention::cache_write(k, v, old_k, old_v, position, 0.0);
                    let context = attention::gqa_batched(
                        q,
                        k.clone(),
                        v.clone(),
                        c.heads,
                        c.kv_heads,
                        c.head_dim,
                        position,
                        0,
                        0,
                        keys,
                    );
                    *past = Some(LayerCache::Full { k, v, capacity });
                    a.out.forward(context * activation::sigmoid(gate))
                }
            };
            let residual = x + attention;
            let normalized = block.post_norm.forward(residual.clone());
            let response = replace(index, &normalized).unwrap_or_else(|| {
                let hidden = activation::silu(block.gate.forward(normalized.clone()))
                    * block.up.forward(normalized);
                block.down.forward(hidden)
            });
            x = residual + response;
            if let Some(dir) = &self.trace {
                let data = x.clone().to_data().try_to_vec::<f32>().unwrap();
                std::fs::write(
                    dir.join(format!("{}-l_out-{index}.f32", cache.position)),
                    data.iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            }
        }
        cache.position += seq;
        let x = x.slice([0..1, seq - 1..seq, 0..c.hidden]);
        self.head.forward(self.norm.forward(x))
    }
}
