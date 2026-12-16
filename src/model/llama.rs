//! Dense Llama GGUF decoder, including SmolLM2 checkpoints.
use super::{
    Model, ModelInfo,
    decoder::{DecoderModel, LoadOptions},
    dense::{DenseCache, DenseConfig, DenseLanguageHead, DenseLayout},
};
use crate::GgufLoader;
use burn::tensor::{Device, Int, Tensor};

pub struct Llama {
    cfg: DenseConfig,
    body: DenseLanguageHead,
}

pub(super) fn ffn_widths(loader: &GgufLoader, layers: usize) -> anyhow::Result<Option<Vec<usize>>> {
    let Some(widths) = loader
        .model()
        .metadata()
        .get("llama.feed_forward_length")
        .and_then(|value| value.as_array())
    else {
        return Ok(None);
    };
    anyhow::ensure!(
        widths.len() == layers && layers > 0,
        "invalid Llama FFN width count"
    );
    widths
        .iter()
        .map(|width| {
            width
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .filter(|&value| value > 0)
                .ok_or_else(|| anyhow::anyhow!("invalid Llama FFN width"))
        })
        .collect::<anyhow::Result<Vec<_>>>()
        .map(Some)
}

impl DenseConfig {
    pub(crate) fn from_llama_gguf(l: &GgufLoader) -> anyhow::Result<Self> {
        let m = l.model().metadata();
        anyhow::ensure!(
            m.get("general.architecture").and_then(|v| v.as_str()) == Some("llama"),
            "expected llama GGUF"
        );
        anyhow::ensure!(
            m.get("general.name")
                .and_then(|v| v.as_str())
                .is_some_and(|name| name.to_ascii_lowercase().contains("smollm2")),
            "only SmolLM2 llama GGUF models are supported"
        );
        let n = |k: &str| -> anyhow::Result<usize> {
            Ok(m.get(&format!("llama.{k}"))
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow::anyhow!("missing llama.{k}"))?
                .try_into()?)
        };
        let f = |k: &str| -> anyhow::Result<f64> {
            m.get(&format!("llama.{k}"))
                .and_then(|v| v.as_f64())
                .ok_or_else(|| anyhow::anyhow!("missing llama.{k}"))
        };
        let heads = n("attention.head_count")?;
        let hidden = n("embedding_length")?;
        anyhow::ensure!(
            heads > 0 && hidden > 0 && hidden % heads == 0,
            "invalid llama head dimensions"
        );
        let head_dim = hidden / heads;
        let layers = n("block_count")?;
        let intermediate = match ffn_widths(l, layers)? {
            Some(widths) => widths.into_iter().max().unwrap_or(0),
            None => n("feed_forward_length")?,
        };
        let c = Self {
            hidden,
            heads,
            head_dim,
            kv_heads: if m.contains_key("llama.attention.head_count_kv") {
                n("attention.head_count_kv")?
            } else {
                heads
            },
            vocab: l.tensor_info("token_embd.weight")?.shape[1].try_into()?,
            layers,
            intermediate,
            context: n("context_length")?,
            epsilon: f("attention.layer_norm_rms_epsilon")?,
            rope_base: if m.contains_key("llama.rope.freq_base") {
                f("rope.freq_base")?
            } else {
                10000.
            },
            kv_f16: true,
        };
        anyhow::ensure!(
            c.vocab > 0
                && c.layers > 0
                && c.intermediate > 0
                && c.context > 0
                && c.kv_heads > 0
                && c.heads % c.kv_heads == 0
                && c.head_dim > 0
                && c.head_dim % 2 == 0
                && c.epsilon.is_finite()
                && c.epsilon > 0.
                && c.rope_base.is_finite()
                && c.rope_base > 0.,
            "invalid llama dimensions or normalization/RoPE parameters"
        );
        if m.contains_key("llama.rope.dimension_count") {
            anyhow::ensure!(
                n("rope.dimension_count")? == head_dim,
                "llama requires full-head RoPE"
            );
        }
        if let Some(s) = m.get("llama.rope.scaling.type").and_then(|v| v.as_str()) {
            anyhow::ensure!(s == "none", "unsupported llama RoPE scaling: {s}");
        }
        anyhow::ensure!(
            !m.contains_key("llama.rope.scale_linear")
                && !m.contains_key("llama.attention.sliding_window")
                && !m.contains_key("llama.attention.key_length")
                && !m.contains_key("llama.attention.value_length"),
            "unsupported SmolLM2 attention or RoPE variant"
        );
        Ok(c)
    }
}

impl Llama {
    /// Compute logits at every position of an independent causal sequence.
    pub fn forward_all_logits(&self, ids: Tensor<2, Int>) -> anyhow::Result<Tensor<3>> {
        self.body.logits(&self.cfg, ids, None, false)
    }
}

impl Model for Llama {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            architecture: Self::ARCHITECTURE,
            context: self.cfg.context,
            vocab: self.cfg.vocab,
        }
    }
}

impl DecoderModel for Llama {
    const ARCHITECTURE: &'static str = "llama";
    type Cache = DenseCache;

    fn load_decoder(
        loader: &GgufLoader,
        options: LoadOptions,
        device: &Device,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !options.q8_activations,
            "Llama currently requires F32 activations"
        );
        let mut cfg = DenseConfig::from_llama_gguf(loader)?;
        cfg.kv_f16 = options.kv_f16;
        let body = DenseLanguageHead::load(loader, &cfg, device, DenseLayout::Llama)?;
        Ok(Self { cfg, body })
    }

    fn new_cache(&self) -> Self::Cache {
        self.body.backbone.new_cache()
    }
    fn cache_position(cache: &Self::Cache) -> usize {
        cache.position
    }
    fn append(&self, ids: Tensor<2, Int>, cache: &mut Self::Cache) -> anyhow::Result<Tensor<3>> {
        self.body.logits(&self.cfg, ids, Some(cache), true)
    }
    fn prefill_chunk_size(&self, prompt_tokens: usize) -> usize {
        self.cfg.prefill_chunk_size(prompt_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf_rs::writer::{GGUFWriter, TensorInfo};

    #[test]
    fn smollm2_metadata_and_unsupported_scaling() -> anyhow::Result<()> {
        fn fixture(scaling: Option<&str>) -> anyhow::Result<(GgufLoader, std::path::PathBuf)> {
            let path = std::env::temp_dir().join(format!(
                "smollm2-config-{}-{}.gguf",
                std::process::id(),
                scaling.unwrap_or("none")
            ));
            let mut writer = GGUFWriter::new(&path, 3)?;
            writer.add_metadata("general.architecture", "llama");
            writer.add_metadata("general.name", "SmolLM2-135M-Instruct");
            for (key, value) in [
                ("embedding_length", 32u32),
                ("attention.head_count", 4),
                ("attention.head_count_kv", 2),
                ("block_count", 1),
                ("feed_forward_length", 64),
                ("context_length", 128),
                ("rope.dimension_count", 8),
            ] {
                writer.add_metadata_u32(&format!("llama.{key}"), value);
            }
            writer.add_metadata_f32("llama.attention.layer_norm_rms_epsilon", 1e-5);
            if let Some(scaling) = scaling {
                writer.add_metadata("llama.rope.scaling.type", scaling);
            }
            writer.add_tensor(TensorInfo {
                name: "token_embd.weight".into(),
                shape: vec![32, 16],
                dtype: 0,
            });
            writer.write()?;
            writer.write_tensor_data(0, &vec![0; 32 * 16 * 4])?;
            writer.finalize()?;
            Ok((GgufLoader::open(path.to_str().unwrap())?, path))
        }

        let (loader, path) = fixture(None)?;
        let cfg = DenseConfig::from_llama_gguf(&loader)?;
        assert_eq!(
            (cfg.hidden, cfg.vocab, cfg.heads, cfg.kv_heads, cfg.head_dim),
            (32, 16, 4, 2, 8)
        );
        assert_eq!(cfg.rope_base, 10000.);
        drop(loader);
        std::fs::remove_file(path)?;

        let (loader, path) = fixture(Some("linear"))?;
        assert!(DenseConfig::from_llama_gguf(&loader).is_err());
        drop(loader);
        std::fs::remove_file(path)?;
        Ok(())
    }
}
