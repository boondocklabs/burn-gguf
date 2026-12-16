//! Dense Qwen3 with Q/K normalization and split-half RoPE.
pub use crate::model::dense::{DenseCache as Qwen3Cache, DenseConfig as Qwen3Config};
use crate::model::dense::{DenseLanguageHead, DenseLayout};
use crate::{
    GgufLoader,
    model::{Model, ModelInfo, decoder},
};
use burn::tensor::{Device, Int, Tensor};

impl Qwen3Config {
    pub fn from_gguf(l: &GgufLoader) -> anyhow::Result<Self> {
        let m = l.model().metadata();
        anyhow::ensure!(
            m.get("general.architecture").and_then(|v| v.as_str()) == Some("qwen3"),
            "expected qwen3 GGUF"
        );
        let n = |k: &str| -> anyhow::Result<usize> {
            Ok(m.get(&format!("qwen3.{k}"))
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow::anyhow!("missing qwen3.{k}"))?
                .try_into()?)
        };
        let f = |k: &str| -> anyhow::Result<f64> {
            m.get(&format!("qwen3.{k}"))
                .and_then(|v| v.as_f64())
                .ok_or_else(|| anyhow::anyhow!("missing qwen3.{k}"))
        };
        let heads = n("attention.head_count")?;
        let hidden = n("embedding_length")?;
        anyhow::ensure!(heads > 0, "zero attention heads");
        let head_dim = if m.contains_key("qwen3.attention.key_length") {
            n("attention.key_length")?
        } else {
            hidden / heads
        };
        let c = Self {
            hidden,
            heads,
            head_dim,
            kv_heads: n("attention.head_count_kv")?,
            vocab: l.tensor_info("token_embd.weight")?.shape[1].try_into()?,
            layers: n("block_count")?,
            intermediate: n("feed_forward_length")?,
            context: n("context_length")?,
            epsilon: f("attention.layer_norm_rms_epsilon")?,
            rope_base: f("rope.freq_base")?,
            kv_f16: true,
        };
        anyhow::ensure!(
            c.hidden > 0
                && c.vocab > 0
                && c.layers > 0
                && c.intermediate > 0
                && c.context > 0
                && c.kv_heads > 0
                && heads % c.kv_heads == 0
                && head_dim > 0
                && head_dim % 2 == 0
                && c.epsilon.is_finite()
                && c.epsilon > 0.
                && c.rope_base.is_finite()
                && c.rope_base > 0.,
            "invalid Qwen3 dimensions or normalization/RoPE parameters"
        );
        if m.contains_key("qwen3.rope.dimension_count") {
            anyhow::ensure!(
                n("rope.dimension_count")? == head_dim,
                "Qwen3 requires full-head RoPE"
            );
        }
        if m.contains_key("qwen3.attention.value_length") {
            anyhow::ensure!(
                n("attention.value_length")? == head_dim,
                "unequal Qwen3 key/value dimensions unsupported"
            );
        }
        if let Some(s) = m.get("qwen3.rope.scaling.type").and_then(|v| v.as_str()) {
            anyhow::ensure!(s == "none", "unsupported Qwen3 RoPE scaling: {s}");
        }
        Ok(c)
    }
}

pub struct Qwen3 {
    pub cfg: Qwen3Config,
    body: DenseLanguageHead,
}
impl Model for Qwen3 {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            architecture: "qwen3",
            context: self.cfg.context,
            vocab: self.cfg.vocab,
        }
    }
}

impl decoder::DecoderModel for Qwen3 {
    const ARCHITECTURE: &'static str = "qwen3";
    type Cache = Qwen3Cache;

    fn load_decoder(
        loader: &GgufLoader,
        options: decoder::LoadOptions,
        device: &Device,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !options.q8_activations,
            "Qwen3 currently requires F32 activations"
        );
        let mut cfg = Qwen3Config::from_gguf(loader)?;
        cfg.kv_f16 = options.kv_f16;
        Self::load(loader, cfg, device)
    }

    fn new_cache(&self) -> Self::Cache {
        Qwen3::new_cache(self)
    }

    fn cache_position(cache: &Self::Cache) -> usize {
        cache.position
    }

    fn append(&self, ids: Tensor<2, Int>, cache: &mut Self::Cache) -> anyhow::Result<Tensor<3>> {
        self.forward_cached(ids, cache)
    }

    fn prefill_chunk_size(&self, prompt_tokens: usize) -> usize {
        self.cfg.prefill_chunk_size(prompt_tokens)
    }
}

impl Qwen3 {
    pub fn load(loader: &GgufLoader, cfg: Qwen3Config, device: &Device) -> anyhow::Result<Self> {
        let body = DenseLanguageHead::load(loader, &cfg, device, DenseLayout::QkNorm)?;
        Ok(Self { cfg, body })
    }

    pub fn new_cache(&self) -> Qwen3Cache {
        self.body.backbone.new_cache()
    }

    pub fn forward_cached(
        &self,
        ids: Tensor<2, Int>,
        cache: &mut Qwen3Cache,
    ) -> anyhow::Result<Tensor<3>> {
        self.body.logits(&self.cfg, ids, Some(cache), true)
    }
}

#[cfg(all(test, feature = "metal", target_os = "macos"))]
mod tests;
