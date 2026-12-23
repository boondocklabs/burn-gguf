//! Cohere Transcribe 2 Nano greedy speech recognition with packed GGUF or BF16 safetensors.
#[cfg(all(feature = "online", target_arch = "wasm32"))]
mod online;
#[cfg(all(feature = "online", target_arch = "wasm32"))]
pub use online::{Adapter, AdapterConfig, Update};
#[cfg(any(test, all(feature = "online", target_arch = "wasm32")))]
mod adapter_policy;
mod alignment;
mod draft;
pub use draft::{Draft, DraftStream, SharedDraftStream};
mod correction;
pub use correction::Correction;
mod encoder;
#[cfg(not(target_arch = "wasm32"))]
mod encoder_kernels;
mod features;
mod layers;
mod proposal;
#[cfg(not(target_arch = "wasm32"))]
mod rotary;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
mod words;

use super::{Model, ModelInfo, rope::rope_tables};
pub use alignment::{TimedTranscript, WordTimestamp};
use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, Tensor, TensorData};
use encoder::Encoder;
use features::Features;
use layers::*;
#[cfg(not(target_arch = "wasm32"))]
use safetensors::SafeTensors;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use tokenizers::Tokenizer;

const DECODER: &str = "transf_decoder._decoder";

#[derive(Clone, Copy, PartialEq)]
enum Execution {
    Reference,
    #[cfg(not(target_arch = "wasm32"))]
    Fused,
    #[cfg(not(target_arch = "wasm32"))]
    Graph,
    #[cfg(not(target_arch = "wasm32"))]
    Auto,
}

impl Execution {
    #[cfg(target_arch = "wasm32")]
    fn gguf(_: &Device) -> Result<Self> {
        Ok(Self::Reference)
    }

    #[cfg(not(target_arch = "wasm32"))]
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
    #[cfg(not(target_arch = "wasm32"))]
    execution: Execution,
    #[cfg(not(target_arch = "wasm32"))]
    decoder_phases: Option<Tensor<2>>,
    draft: Option<draft::Head>,
    alignment: Option<alignment::Heads>,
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
    #[cfg(not(target_arch = "wasm32"))]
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
        let alignment =
            match std::fs::read_to_string(dir.join("alignment_tokenizer/tokenizer.json")) {
                Ok(json) => Some(json),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return Err(e.into()),
            };
        let data = std::fs::read(dir.join("model.safetensors"))?;
        Self::build(
            Weights(Source::Safe(SafeTensors::deserialize(&data)?), device),
            tokenizer,
            alignment.as_deref(),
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
        let alignment = meta
            .get("tokenizer.alignment.json")
            .and_then(|v| v.as_str());
        if alignment.is_some() {
            for (key, expected) in [
                ("ctc_layer", alignment::CTC_LAYER),
                ("boundary_layer", alignment::BOUNDARY_LAYER),
                ("blank_id", alignment::BLANK),
            ] {
                ensure!(
                    meta.get(&format!("cohere_asr_v2.alignment.{key}"))
                        .and_then(|v| v.as_u64())
                        == Some(expected as u64),
                    "incompatible Nano alignment metadata {key}"
                );
            }
        }
        Self::build(
            Weights(Source::Gguf(loader, Execution::gguf(device)?), device),
            tokenizer,
            alignment,
        )
    }

    fn build(w: Weights, tokenizer: Tokenizer, alignment_json: Option<&str>) -> Result<Self> {
        ensure!(
            prompt(&tokenizer, Some("en"), TranscriptMode::Verbatim)? == [13764, 7, 4, 5, 221, 62]
                && tokenizer.token_to_id("<|endoftext|>") == Some(3),
            "incompatible Nano tokenizer"
        );

        #[cfg(not(target_arch = "wasm32"))]
        let execution = match &w.0 {
            Source::Gguf(_, mode) => *mode,
            Source::Safe(_) => Execution::Reference,
        };
        // Positions are fixed for the lifetime of the packed decoder.
        #[cfg(not(target_arch = "wasm32"))]
        let decoder_phases = (execution != Execution::Reference).then(|| {
            let (cos, sin) = rope_tables(0, rotary::LIMIT, 128, 10000., w.1);
            Tensor::cat(
                vec![
                    cos.reshape([rotary::LIMIT, 64]),
                    sin.reshape([rotary::LIMIT, 64]),
                ],
                1,
            )
        });
        Ok(Self {
            #[cfg(not(target_arch = "wasm32"))]
            execution,
            #[cfg(not(target_arch = "wasm32"))]
            decoder_phases,
            draft: draft::Head::load(&w)?,
            alignment: alignment_json
                .map(|json| alignment::Heads::load(&w, json))
                .transpose()?,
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
    #[cfg(not(target_arch = "wasm32"))]
    pub fn transcribe(
        &self,
        pcm: &[f32],
        language: Option<&str>,
        mode: TranscriptMode,
    ) -> Result<String> {
        futures_lite::future::block_on(self.transcribe_async(pcm, language, mode))
    }

    /// Async version for devices that require nonblocking readback.
    pub async fn transcribe_async(
        &self,
        pcm: &[f32],
        language: Option<&str>,
        mode: TranscriptMode,
    ) -> Result<String> {
        let prompt = prompt(&self.tokenizer, language, mode)?;
        let mel = self.mel(pcm)?;
        self.decode(self.encoder.apply(mel, |_, _| Ok(()))?, &prompt)
            .await
    }

    /// Time words in seconds using the auxiliary CTC and boundary heads.
    /// The encoder runs once. Older text-only checkpoints need reconversion.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn transcribe_with_timestamps(
        &self,
        pcm: &[f32],
        language: Option<&str>,
        mode: TranscriptMode,
    ) -> Result<TimedTranscript> {
        futures_lite::future::block_on(self.transcribe_with_timestamps_async(pcm, language, mode))
    }

    /// Async version for devices that require nonblocking readback.
    pub async fn transcribe_with_timestamps_async(
        &self,
        pcm: &[f32],
        language: Option<&str>,
        mode: TranscriptMode,
    ) -> Result<TimedTranscript> {
        Ok(self
            .transcribe_timed_with_draft_async(pcm, language, mode, &[], 0)
            .await?
            .0)
    }

    /// Use the original encoder for both verification and alignment. An empty
    /// proposal or zero width preserves the standard optimized greedy decoder.
    pub async fn transcribe_timed_with_draft_async(
        &self,
        pcm: &[f32],
        language: Option<&str>,
        mode: TranscriptMode,
        proposal: &[u32],
        width: usize,
    ) -> Result<(TimedTranscript, Option<Correction>)> {
        ensure!(
            width <= 64 && proposal.iter().all(|&id| id < 16384),
            "invalid draft or verification width"
        );
        let heads = self.alignment.as_ref().context(
            "timestamps require alignment_tokenizer/tokenizer.json and both auxiliary heads. \
             Reconvert text-only GGUF files with the Nano profile",
        )?;
        let prompt = prompt(&self.tokenizer, language, mode)?;
        let mel = self.mel(pcm)?;
        let mut ctc = None;
        let mut boundary = None;
        let encoded = self.encoder.apply(mel.clone(), |i, x| {
            match i {
                alignment::CTC_LAYER => ctc = Some(x.clone()),
                alignment::BOUNDARY_LAYER => boundary = Some(x.clone()),
                _ => {}
            }
            Ok(())
        })?;
        let (text, verification) = if proposal.is_empty() || width == 0 {
            (self.decode(encoded, &prompt).await?, None)
        } else {
            let verified = self
                .verify_prefix(encoded, proposal, width, language, mode)
                .await?;
            (verified.text.clone(), Some(verified))
        };
        let timed = heads
            .align(
                &self.tokenizer,
                text,
                language,
                mel,
                ctc.context("missing CTC layer")?,
                boundary.context("missing boundary layer")?,
            )
            .await?;
        Ok((timed, verification))
    }

    fn mel(&self, pcm: &[f32]) -> Result<Tensor<2>> {
        let features = self.features.extract(pcm)?;
        let device = self.device.clone();
        let frames = features.len() / 128;
        Ok(Tensor::from_data(
            TensorData::new(features, [frames, 128]),
            &device,
        ))
    }

    async fn decode(&self, encoded: Tensor<2>, prompt: &[u32]) -> Result<String> {
        let device = self.device.clone();
        let audio = self.bridge.apply(encoded);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(phases) = &self.decoder_phases
            && let Some(weights) = self.embedding.packed()
        {
            let ids = layers::decode(self, weights, audio, prompt, phases)?;
            return self.text(&ids);
        }
        #[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
        if let Some(ids) = layers::webgraph::decode(self, audio.clone(), prompt).await? {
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
                x = layer.step(x, &tables, cache, None);
            }
            if let Some(&next) = prompt.get(pos + 1) {
                token = next;
                continue;
            }
            let logits = self.embedding.apply(self.norm.apply(x));
            let next: i64 = logits.argmax(1).into_scalar_async().await?;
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
    fn step(
        &self,
        x: Tensor<2>,
        tables: &Tables,
        cache: &mut Cache,
        mask: Option<&Tensor<3>>,
    ) -> Tensor<2> {
        let y = self.self_norm.apply(x.clone());
        let (k, v) = self.attention.keys_values(y.clone(), Some(tables));
        let kv = match cache.history.take() {
            Some((keys, values)) => (
                Tensor::cat(vec![keys, k], 1),
                Tensor::cat(vec![values, v], 1),
            ),
            None => (k, v),
        };
        let x = x + self.attention.apply_with_mask(y, &kv, Some(tables), mask);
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
            if model.alignment.is_some() {
                let timed = model.transcribe_with_timestamps(&pcm, Some("en"), mode)?;
                assert_eq!(timed.text, text);
                assert!(timed.refined && timed.unaligned_words.is_empty());
                let expected = sample["outputs"][key]["words"].as_array().unwrap();
                assert_eq!(timed.words.len(), expected.len());
                for (word, reference) in timed.words.iter().zip(expected) {
                    assert_eq!(reference[0], word.text);
                    // Allow a single CTC frame for rounding and quantization.
                    assert!((word.start - reference[1].as_f64().unwrap()).abs() <= 0.081);
                    assert!((word.end - reference[2].as_f64().unwrap()).abs() <= 0.081);
                }
            } else {
                assert!(
                    model
                        .transcribe_with_timestamps(&pcm, Some("en"), mode)
                        .is_err()
                );
            }
        }
        Ok(())
    }
}
