//! Cohere Transcribe 2 Nano greedy speech recognition with the original BF16 safetensors.
mod encoder;
mod features;
mod layers;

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

pub struct TranscribeNano {
    features: Features,
    encoder: Encoder,
    bridge: Linear,
    embedding: Tensor<2>,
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
    /// Load model.safetensors and tokenizer.json from CohereLabs/cohere-transcribe-2.0-nano.
    pub fn load(dir: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let dir = dir.as_ref();
        let tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::from_boxed)?;
        ensure!(
            prompt(&tokenizer, Some("en"), TranscriptMode::Verbatim)? == [13764, 7, 4, 5, 221, 62]
                && tokenizer.token_to_id("<|endoftext|>") == Some(3),
            "incompatible Nano tokenizer"
        );
        let data = std::fs::read(dir.join("model.safetensors"))?;
        let w = Weights(SafeTensors::deserialize(&data)?, device);
        Ok(Self {
            features: Features {
                window: w.values("preprocessor.featurizer.window", &[400])?,
                filters: w.values("preprocessor.featurizer.fb", &[1, 128, 257])?,
            },
            encoder: Encoder::load(&w)?,
            bridge: w.linear(&format!("{DECODER}.encoder_bridge"), 768, 1024, false)?,
            embedding: w.get(
                &format!("{DECODER}.embedding.token_embedding.weight"),
                [16384, 1024],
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
        let device = self.embedding.device();
        let frames = features.len() / 128;
        let mel = Tensor::from_data(TensorData::new(features, [frames, 128]), &device);
        let audio = self.bridge.apply(self.encoder.apply(mel));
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
            let row = token as usize;
            let mut x = self.embedding.clone().slice([row..row + 1, 0..1024]);
            for (layer, cache) in self.layers.iter().zip(&mut caches) {
                x = layer.step(x, &tables, cache);
            }
            if let Some(&next) = prompt.get(pos + 1) {
                token = next;
                continue;
            }
            let logits = self
                .norm
                .apply(x)
                .matmul(self.embedding.clone().transpose());
            let next: i64 = logits.argmax(1).into_scalar();
            if next == 3 {
                break;
            }
            token = next as u32;
            generated.push(token);
        }
        Ok(self
            .tokenizer
            .decode(&generated, true)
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
        let model = TranscribeNano::load(root, &Device::default())?;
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
