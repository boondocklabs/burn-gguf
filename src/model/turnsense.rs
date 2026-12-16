//! TurnSense end-of-utterance classification for version 1 GGUF checkpoints.

use super::{
    Model, ModelInfo,
    decoder::tokens,
    dense::{DenseBackbone, DenseConfig, DenseLayout, linear},
};
use crate::{GgufLoader, packed::PackedLinear};
use anyhow::{Context, ensure};
use burn::tensor::{Device, activation};

/// A model that assigns class probabilities to a complete sequence of token IDs.
pub trait SequenceClassifier: Model {
    type Prediction;

    fn classify_tokens(&self, ids: &[u32]) -> anyhow::Result<Self::Prediction>;
}

pub struct TurnSense {
    backbone: DenseBackbone,
    classifier: PackedLinear,
    config: DenseConfig,
    device: Device,
    #[cfg(feature = "turnsense-text")]
    tokenizer: tokenizers::Tokenizer,
}

#[derive(Clone, Copy, Debug)]
pub struct TurnSensePrediction {
    pub prob_non_eou: f32,
    pub prob_eou: f32,
}

impl TurnSensePrediction {
    /// The argmax class. Label 1 means end of utterance, and label 0 wins ties.
    pub fn is_end_of_utterance(self) -> bool {
        self.prob_eou > self.prob_non_eou
    }
}

impl TurnSense {
    pub fn load(loader: &GgufLoader, device: &Device) -> anyhow::Result<Self> {
        let metadata = loader.model().metadata();
        ensure!(
            metadata
                .get("general.architecture")
                .and_then(|v| v.as_str())
                == Some("turnsense"),
            "expected turnsense GGUF"
        );
        let integer = |key: &str| -> anyhow::Result<usize> {
            Ok(metadata
                .get(key)
                .and_then(|v| v.as_u64())
                .with_context(|| format!("missing or invalid {key}"))?
                .try_into()?)
        };
        let n = |key: &str| integer(&format!("turnsense.{key}"));
        let positive_float = |key: &str| -> anyhow::Result<f64> {
            let value = metadata
                .get(key)
                .and_then(|v| v.as_f64())
                .with_context(|| format!("missing or invalid {key}"))?;
            ensure!(value.is_finite() && value > 0., "invalid {key}");
            Ok(value)
        };
        ensure!(
            n("file_version")? == 1,
            "unsupported TurnSense GGUF version"
        );
        ensure!(
            integer("classifier.num_labels")? == 2,
            "expected two TurnSense labels"
        );
        let config = DenseConfig {
            hidden: n("embedding_length")?,
            vocab: n("vocab_size")?,
            layers: n("block_count")?,
            intermediate: n("feed_forward_length")?,
            heads: n("attention.head_count")?,
            kv_heads: n("attention.head_count_kv")?,
            head_dim: n("attention.key_length")?,
            context: n("context_length")?,
            epsilon: positive_float("turnsense.attention.layer_norm_rms_epsilon")?,
            rope_base: positive_float("turnsense.rope.freq_base")?,
            kv_f16: false,
        };
        ensure!(
            config.vocab > 0
                && config.layers > 0
                && config.intermediate > 0
                && config.context > 0
                && config.kv_heads > 0
                && config.head_dim > 0
                && config.head_dim % 2 == 0
                && config.heads % config.kv_heads == 0
                && config.heads.checked_mul(config.head_dim) == Some(config.hidden)
                && config.hidden > 0
                && n("attention.value_length")? == config.head_dim,
            "invalid TurnSense dimensions"
        );
        #[cfg(feature = "turnsense-text")]
        let tokenizer = tokenizer::load(loader, config.vocab)?;
        let device = device.clone().without_autodiff();
        let classifier = linear(loader, "classifier.weight", config.hidden, 2, &device)?;
        let backbone = DenseBackbone::load(loader, &config, &device, DenseLayout::TurnSense)?;
        Ok(Self {
            backbone,
            classifier,
            config,
            device,
            #[cfg(feature = "turnsense-text")]
            tokenizer,
        })
    }

    /// Apply the TurnSense user prefix and keep the first context-length tokens.
    #[cfg(feature = "turnsense-text")]
    pub fn tokenize(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        let prompt = format!("<|user|> {text}");
        let encoding = self
            .tokenizer
            .encode(prompt, false)
            .map_err(|err| anyhow::anyhow!("TurnSense tokenization failed: {err}"))?;
        let ids = encoding.get_ids();
        Ok(ids[..ids.len().min(self.config.context)].to_vec())
    }

    #[cfg(feature = "turnsense-text")]
    pub fn classify_text(&self, text: &str) -> anyhow::Result<TurnSensePrediction> {
        self.classify_tokens(&self.tokenize(text)?)
    }
}

impl Model for TurnSense {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            architecture: "turnsense",
            context: self.config.context,
            vocab: self.config.vocab,
        }
    }
}

impl SequenceClassifier for TurnSense {
    type Prediction = TurnSensePrediction;

    fn classify_tokens(&self, ids: &[u32]) -> anyhow::Result<Self::Prediction> {
        ensure!(
            !ids.is_empty() && ids.len() <= self.config.context,
            "TurnSense expects 1 to {} tokens",
            self.config.context
        );
        ensure!(
            ids.iter().all(|&id| (id as usize) < self.config.vocab),
            "TurnSense token ID out of range"
        );
        let input = tokens(ids, &self.device)?;
        let hidden = self.backbone.last_hidden(&self.config, input, None)?;
        let probs = activation::softmax(self.classifier.forward(hidden), 2)
            .try_to_data()?
            .try_to_vec::<f32>()?;
        ensure!(
            probs.iter().all(|p| p.is_finite()),
            "non-finite TurnSense probabilities"
        );
        Ok(TurnSensePrediction {
            prob_non_eou: probs[0],
            prob_eou: probs[1],
        })
    }
}

#[cfg(feature = "turnsense-text")]
mod tokenizer {
    use super::*;
    use tokenizers::{
        AddedToken, Tokenizer,
        models::bpe::{BPE, Vocab},
        pre_tokenizers::{byte_level::ByteLevel, digits::Digits, sequence::Sequence},
    };

    pub(super) fn load(loader: &GgufLoader, vocab_size: usize) -> anyhow::Result<Tokenizer> {
        let metadata = loader.model().metadata();
        let array = |key: &str| {
            metadata
                .get(key)
                .and_then(|v| v.as_array())
                .with_context(|| format!("missing or invalid {key}"))
        };
        let tokens = array("tokenizer.ggml.tokens")?;
        let types = array("tokenizer.ggml.token_type")?;
        ensure!(
            tokens.len() == vocab_size && types.len() == vocab_size,
            "invalid TurnSense vocabulary size"
        );
        let mut vocab = Vocab::default();
        let mut special = Vec::new();
        for (i, (token, kind)) in tokens.iter().zip(types).enumerate() {
            let token = token
                .as_str()
                .context("invalid TurnSense vocabulary token")?;
            let kind = kind.as_i64().context("invalid TurnSense token type")?;
            vocab.insert(token.to_owned(), u32::try_from(i)?);
            if kind == 2 && !token.is_empty() {
                special.push(AddedToken::from(token, true));
            }
        }
        let merges = array("tokenizer.ggml.merges")?
            .iter()
            .map(|merge| {
                let (left, right) = merge
                    .as_str()
                    .and_then(|s| s.split_once(' '))
                    .filter(|(left, right)| !left.is_empty() && !right.is_empty())
                    .context("invalid TurnSense BPE merge")?;
                Ok((left.to_owned(), right.to_owned()))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .map_err(|err| anyhow::anyhow!("invalid TurnSense BPE vocabulary: {err}"))?;
        let mut tokenizer = Tokenizer::new(bpe);
        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
            Digits::new(true).into(),
            ByteLevel::new(false, true, true).into(),
        ])));
        tokenizer.add_special_tokens(&special);
        Ok(tokenizer)
    }
}
