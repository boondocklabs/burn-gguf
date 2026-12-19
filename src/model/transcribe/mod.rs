//! Cohere Transcribe 2 Nano greedy speech recognition with packed GGUF or BF16 safetensors.
mod encoder;
mod features;
mod layers;
mod rotary;

use super::{Model, ModelInfo, dense::rope_tables};
use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, Tensor, TensorData};
use encoder::Encoder;
use features::Features;
use layers::*;
use safetensors::SafeTensors;
use std::path::Path;
use tokenizers::Tokenizer;

const DECODER: &str = "transf_decoder._decoder";

#[derive(Clone, Copy, PartialEq)]
enum Execution {
    Reference,
    Fused,
    Graph,
    Auto,
}

impl Execution {
    fn gguf(device: &Device) -> Result<Self> {
        let requested = std::env::var("BURN_GGUF_NANO_EXECUTION").or_else(|e| match e {
            std::env::VarError::NotPresent => std::env::var("BURN_GGUF_NANO_CUDA"),
            _ => Err(e),
        });
        let mode = match requested.as_deref() {
            Ok("reference") => Self::Reference,
            Ok("fused") => Self::Fused,
            Ok("graph") => Self::Graph,
            Ok("auto") | Err(std::env::VarError::NotPresent) => Self::Auto,
            _ => anyhow::bail!("BURN_GGUF_NANO_EXECUTION expects auto, graph, fused or reference"),
        };
        if mode != Self::Reference && !rotary::supported(device) {
            ensure!(
                mode == Self::Auto,
                "Nano fused decoding requires fixed-width CubeCL plane operations"
            );
            return Ok(Self::Reference);
        }
        Ok(mode)
    }
}

pub struct TranscribeNano {
    execution: Execution,
    features: Features,
    encoder: Encoder,
    bridge: Linear,
    embedding: Linear,
    device: Device,
    layers: Vec<DecoderLayer>,
    norm: Norm,
    tokenizer: Tokenizer,
}
impl Model for TranscribeNano {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            architecture: "cohere_asr_v2",
            context: 4096,
            vocab: 16384,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub enum TranscriptMode {
    #[default]
    Verbatim,
    Clean,
}

fn prompt(tokenizer: &Tokenizer, language: Option<&str>, mode: TranscriptMode) -> Result<Vec<u32>> {
    let language = language.unwrap_or("unklang");
    ensure!(
        matches!(
            language,
            "ar" | "de"
                | "el"
                | "en"
                | "es"
                | "fr"
                | "it"
                | "ja"
                | "ko"
                | "nl"
                | "pl"
                | "pt"
                | "vi"
                | "zh"
                | "unklang"
        ),
        "unsupported language {language}"
    );
    let mode = match mode {
        TranscriptMode::Verbatim => "<|verbatim|>",
        TranscriptMode::Clean => "<|clean|>",
    };
    [
        "▁",
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|pnc|>",
        mode,
        &format!("<|{language}|>"),
    ]
    .iter()
    .map(|s| {
        tokenizer
            .token_to_id(s)
            .with_context(|| format!("missing prompt token {s}"))
    })
    .collect()
}

impl TranscribeNano {
    /// Load a self-contained Nano GGUF or a directory of original model files.
    /// GGUF uses CubeCL graph replay and tensor-core prefill where supported.
    /// Set BURN_GGUF_NANO_EXECUTION=graph for FP32 projections or reference for
    /// the original eager implementation.
    pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let dir = path.as_ref();
        if dir.is_file() {
            return Self::from_gguf(
                &crate::GgufLoader::open(dir.to_str().context("non-UTF8 GGUF path")?)?,
                device,
            );
        }
        let tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::from_boxed)?;
        let data = std::fs::read(dir.join("model.safetensors"))?;
        Self::build(
            Weights(Source::Safe(SafeTensors::deserialize(&data)?), device),
            tokenizer,
        )
    }

    pub fn from_gguf(loader: &crate::GgufLoader, device: &Device) -> Result<Self> {
        let meta = loader.model().metadata();
        ensure!(
            loader.model().model_family() == "cohere_asr_v2",
            "expected cohere_asr_v2 GGUF"
        );
        for (key, value) in [
            ("audio.sample_rate", 16000),
            ("audio.hop_length", 160),
            ("audio.mel_bins", 128),
            ("encoder.block_count", 24),
            ("encoder.embedding_length", 768),
            ("encoder.attention.head_count", 8),
            ("decoder.block_count", 4),
            ("decoder.embedding_length", 1024),
            ("decoder.attention.head_count", 8),
            ("decoder.attention.head_count_kv", 4),
            ("vocab_size", 16384),
            ("context_length", 4096),
        ] {
            ensure!(
                meta.get(&format!("cohere_asr_v2.{key}"))
                    .and_then(|x| x.as_u64())
                    == Some(value),
                "missing or incompatible Nano metadata {key}"
            );
        }
        let json = meta
            .get("tokenizer.huggingface.json")
            .and_then(|x| x.as_str())
            .context("missing Nano tokenizer")?;
        let tokenizer =
            Tokenizer::from_bytes(json.as_bytes()).map_err(anyhow::Error::from_boxed)?;
        Self::build(
            Weights(Source::Gguf(loader, Execution::gguf(device)?), device),
            tokenizer,
        )
    }

    fn build(w: Weights, tokenizer: Tokenizer) -> Result<Self> {
        ensure!(
            prompt(&tokenizer, Some("en"), TranscriptMode::Verbatim)? == [13764, 7, 4, 5, 221, 62]
                && tokenizer.token_to_id("<|endoftext|>") == Some(3),
            "incompatible Nano tokenizer"
        );

        Ok(Self {
            execution: match &w.0 {
                Source::Gguf(_, mode) => *mode,
                Source::Safe(_) => Execution::Reference,
            },
            features: Features {
                window: w.values("preprocessor.featurizer.window", &[400])?,
                filters: w.values("preprocessor.featurizer.fb", &[1, 128, 257])?,
            },
            encoder: Encoder::load(&w)?,
            bridge: w.linear(&format!("{DECODER}.encoder_bridge"), 768, 1024, false)?,
            device: w.1.clone(),
            embedding: w.linear(
                &format!("{DECODER}.embedding.token_embedding"),
                1024,
                16384,
                false,
            )?,
            layers: (0..4)
                .map(|i| DecoderLayer::load(&w, i))
                .collect::<Result<_>>()?,
            norm: w.norm(&format!("{DECODER}.final_norm"), 1024)?,
            tokenizer,
        })
    }

    /// Transcribe one normalized 16 kHz mono clip (20 ms to 35 s).
    /// Pass None for automatic language detection or a supported two-letter code.
    pub fn transcribe(
        &self,
        pcm: &[f32],
        language: Option<&str>,
        mode: TranscriptMode,
    ) -> Result<String> {
        let prompt = prompt(&self.tokenizer, language, mode)?;
        let features = self.features.extract(pcm)?;
        let device = self.device.clone();
        let frames = features.len() / 128;
        let mel = Tensor::from_data(TensorData::new(features, [frames, 128]), &device);
        let audio = self.bridge.apply(self.encoder.apply(mel));
        if self.execution != Execution::Reference
            && let Some(weights) = self.embedding.packed()
        {
            let ids = layers::decode(self, weights, audio, &prompt)?;
            return self.text(&ids);
        }
        let mut caches: Vec<_> = self
            .layers
            .iter()
            .map(|layer| Cache {
                audio: layer.cross.keys_values(audio.clone(), None),
                history: None,
            })
            .collect();
        let mut generated = vec![];
        let mut token = prompt[0];
        for pos in 0..511 {
            let tables = rope_tables(pos, 1, 128, 10000., &device);
            let mut x = self.embedding.embedding(token, &device)?;
            for (layer, cache) in self.layers.iter().zip(&mut caches) {
                x = layer.step(x, &tables, cache);
            }
            if let Some(&next) = prompt.get(pos + 1) {
                token = next;
                continue;
            }
            let logits = self.embedding.apply(self.norm.apply(x));
            let next: i64 = logits.argmax(1).into_scalar();
            if next == 3 {
                break;
            }
            token = next as u32;
            generated.push(token);
        }
        self.text(&generated)
    }

    fn text(&self, generated: &[u32]) -> Result<String> {
        Ok(self
            .tokenizer
            .decode(generated, true)
            .map_err(anyhow::Error::from_boxed)?
            .trim()
            .to_owned())
    }
}

struct Cache {
    audio: Kv,
    history: Option<Kv>,
}
struct DecoderLayer {
    self_norm: Norm,
    attention: Attention,
    cross_norm: Norm,
    cross: Attention,
    ffn_norm: Norm,
    ffn: Ffn,
}
impl DecoderLayer {
    fn load(w: &Weights, i: usize) -> Result<Self> {
        let p = format!("{DECODER}.layers.{i}");
        Ok(Self {
            self_norm: w.norm(&format!("{p}.self_norm"), 1024)?,
            attention: w.attention(&format!("{p}.self_attention"), Kind::Decoder)?,
            cross_norm: w.norm(&format!("{p}.cross_norm"), 1024)?,
            cross: w.attention(&format!("{p}.cross_attention"), Kind::Cross)?,
            ffn_norm: w.norm(&format!("{p}.ffn_norm"), 1024)?,
            ffn: w.ffn(&format!("{p}.ffn"), 1024, false)?,
        })
    }
    fn step(&self, x: Tensor<2>, tables: &Tables, cache: &mut Cache) -> Tensor<2> {
        let y = self.self_norm.apply(x.clone());
        let (k, v) = self.attention.keys_values(y.clone(), Some(tables));
        let kv = match cache.history.take() {
            Some((keys, values)) => (
                Tensor::cat(vec![keys, k], 1),
                Tensor::cat(vec![values, v], 1),
            ),
            None => (k, v),
        };
        let x = x + self.attention.apply(y, &kv, Some(tables));
        cache.history = Some(kv);
        let x = x.clone()
            + self
                .cross
                .apply(self.cross_norm.apply(x), &cache.audio, None);
        x.clone() + self.ffn.apply(self.ffn_norm.apply(x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "set TRANSCRIBE_NANO_DIR to the model snapshot including tests/"]
    fn english_reference() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var("TRANSCRIBE_NANO_DIR")?);
        let tests = root.join("tests");
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(tests.join("samples.json"))?)?;
        let sample = manifest["samples"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["sample_id"] == "en_us-1671__row_000110")
            .unwrap();
        let mut wav = hound::WavReader::open(tests.join(sample["audio"].as_str().unwrap()))?;
        let pcm = wav
            .samples::<i16>()
            .map(|x| x.map(|v| v as f32 / 32768.))
            .collect::<Result<Vec<_>, _>>()?;
        let path = std::env::var_os("TRANSCRIBE_NANO_GGUF")
            .map(std::path::PathBuf::from)
            .unwrap_or(root);
        let model = TranscribeNano::load(path, &Device::default())?;
        for (key, mode) in [
            ("verbatim", TranscriptMode::Verbatim),
            ("clean", TranscriptMode::Clean),
        ] {
            let text = model.transcribe(&pcm, Some("en"), mode)?;
            assert_eq!(sample["outputs"][key]["nemo_transcript"], text);
        }
        Ok(())
    }
}
