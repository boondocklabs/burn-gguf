//! Optional vocabulary CTC tap. The alignment vocabulary is unrelated.
use super::{
    TranscribeNano, TranscriptMode,
    layers::{Source, Weights},
};
use anyhow::{Context, Result, ensure};
use burn::tensor::{Tensor, TensorData};
use std::collections::BTreeMap;

/// Provisional text and IDs in the ordinary Nano decoder vocabulary.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Draft {
    /// Number of completed encoder blocks (one-based).
    pub block: usize,
    pub ids: Vec<u32>,
    pub text: String,
}

#[derive(Debug, PartialEq)]
struct Config {
    block: usize,
    int8: bool,
    attention_chunks: usize,
}

impl Config {
    fn parse(meta: &BTreeMap<String, serde_json::Value>) -> Result<Option<Self>> {
        if !meta.keys().any(|k| k.starts_with("cohere_asr_v2.ctc.")) {
            return Ok(None);
        }
        let number = |name: &str| {
            meta.get(&format!("cohere_asr_v2.ctc.{name}"))
                .and_then(|v| v.as_u64())
                .with_context(|| format!("missing or invalid cohere_asr_v2.ctc.{name}"))
        };
        ensure!(number("version")? == 1, "unsupported Nano draft version");
        ensure!(number("blank")? == 0, "expected Nano draft blank ID 0");
        let block = number("block")?;
        ensure!((1..=24).contains(&block), "invalid Nano draft block");
        let int8 = meta
            .get("cohere_asr_v2.ctc.int8")
            .map(|v| v.as_bool().context("invalid Nano draft int8 flag"))
            .transpose()?
            .unwrap_or(true);
        let attention_chunks = if meta.contains_key("cohere_asr_v2.ctc.attention_chunks") {
            number("attention_chunks")?
        } else {
            4
        };
        ensure!(
            (1..=512).contains(&attention_chunks),
            "invalid attention window"
        );
        Ok(Some(Self {
            attention_chunks: attention_chunks as usize,
            block: block as usize,
            int8,
        }))
    }
}

pub(super) struct Head {
    config: Config,
    weight: Tensor<2>,
    bias: Tensor<2>,
    mean: Tensor<2>,
    std: Tensor<2>,
}

// Match the training checkpoint's symmetric rowwise quantization.
pub(super) fn round_int8(x: Tensor<2>) -> Tensor<2> {
    let scale = x.clone().abs().max_dim(1).clamp_min(1e-9) / 127.;
    (x / scale.clone()).round().clamp(-127., 127.) * scale
}

fn collapse(frames: &[i32], previous: &mut i32) -> Vec<u32> {
    let mut ids = Vec::new();
    for &id in frames {
        if id != 0 && id != *previous {
            ids.push(id as u32);
        }
        *previous = id;
    }
    ids
}

impl Head {
    pub(super) fn load(w: &Weights<'_>) -> Result<Option<Self>> {
        let Source::Gguf(loader, _) = &w.0 else {
            return Ok(None);
        };
        let Some(config) = Config::parse(loader.model().metadata())? else {
            return Ok(None);
        };
        let get = |key: &str, shape: [usize; 2]| -> Result<Tensor<2>> {
            let values = w
                .values(key, &shape)
                .with_context(|| format!("invalid Nano draft tensor {key}"))?;
            ensure!(
                values
                    .iter()
                    .all(|v| v.is_finite() && (key != "ctc.std" || *v > 0.)),
                "invalid Nano draft values in {key}"
            );
            Ok(Tensor::from_data(TensorData::new(values, shape), w.1))
        };
        let weight = get("ctc.weight", [16384, 768])?;
        Ok(Some(Self {
            weight: if config.int8 {
                round_int8(weight)
            } else {
                weight
            }
            .transpose(),
            bias: get("ctc.bias", [1, 16384])?,
            mean: get("ctc.mean", [1, 768])?,
            std: get("ctc.std", [1, 768])?,
            config,
        }))
    }

    async fn project(
        &self,
        hidden: Tensor<2>,
        previous: &mut i32,
        #[cfg(all(feature = "online", target_arch = "wasm32"))] adapter: Option<&super::Adapter>,
    ) -> Result<Vec<u32>> {
        let x = (hidden - self.mean.clone()) / self.std.clone();
        let x = if self.config.int8 { round_int8(x) } else { x };
        #[cfg(all(feature = "online", target_arch = "wasm32"))]
        let delta = adapter.map(|a| a.head.apply(x.clone()));
        let logits = x.matmul(self.weight.clone()) + self.bias.clone();
        #[cfg(all(feature = "online", target_arch = "wasm32"))]
        let logits = if let Some(d) = delta {
            logits + d
        } else {
            logits
        };
        let frames = logits
            .argmax(1)
            .into_data_async()
            .await?
            .try_into_vec_as::<i32>()?;
        Ok(collapse(&frames, previous))
    }
}

impl TranscribeNano {
    /// The trained draft tap, if present. Independent of the timestamp heads.
    pub fn draft_block(&self) -> Option<usize> {
        self.draft.as_ref().map(|head| head.config.block)
    }

    /// Deliver one full-context draft before the remaining encoder blocks and
    /// decoder run. Without a draft head this returns ordinary transcription
    /// and never calls the callback. The final decoder ignores provisional IDs.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn transcribe_with_draft(
        &self,
        pcm: &[f32],
        language: Option<&str>,
        mode: TranscriptMode,
        on_draft: impl FnOnce(Draft),
    ) -> Result<String> {
        let Some(head) = &self.draft else {
            return self.transcribe(pcm, language, mode);
        };
        let prompt = super::prompt(&self.tokenizer, language, mode)?;
        let mut callback = Some(on_draft);
        let encoded = self
            .encoder
            .with_draft(self.mel(pcm)?, head.config.block, |hidden| {
                let ids = futures_lite::future::block_on(head.project(hidden.clone(), &mut 0))?;
                let text = self.text(&ids)?;
                let emit = callback.take().context("duplicate Nano draft tap")?;
                emit(Draft {
                    block: head.config.block,
                    ids,
                    text,
                });
                Ok(())
            })?;
        futures_lite::future::block_on(self.decode(encoded, &prompt))
    }
}

/// One utterance. Lower blocks use bounded history. Corrections can revisit
/// every accumulated row without rerunning the lower blocks.
pub type DraftStream<'a> = Stream<&'a TranscribeNano>;
/// An owned stream sharing the model with other browser calls.
pub type SharedDraftStream = Stream<std::rc::Rc<TranscribeNano>>;
pub struct Stream<M> {
    model: M,
    block: usize,
    encoder: super::encoder::Stream,
    samples: Vec<f32>,
    frames: usize,
    mean: [f64; 128],
    m2: [f64; 128],
    previous: i32,
    finished: bool,
    chunk_samples: usize,
    hidden: Vec<Tensor<2>>,
    ids: Vec<u32>,
    proposal: super::proposal::Proposal,
}

impl TranscribeNano {
    /// Start a 16 kHz mono stream. Each 80 ms gives one subsampled encoder row.
    pub fn draft_stream(&self, chunk_ms: usize) -> Result<DraftStream<'_>> {
        Stream::new(self, chunk_ms)
    }

    pub fn shared_draft_stream(
        self: &std::rc::Rc<Self>,
        chunk_ms: usize,
    ) -> Result<SharedDraftStream> {
        Stream::new(self.clone(), chunk_ms)
    }
}

impl<M: std::ops::Deref<Target = TranscribeNano>> Stream<M> {
    fn new(model: M, chunk_ms: usize) -> Result<Self> {
        let head = model.draft.as_ref().context("no vocabulary CTC head")?;
        ensure!(
            (80..=35000).contains(&chunk_ms) && chunk_ms.is_multiple_of(80),
            "chunk duration must be a multiple of 80 ms up to 35 seconds"
        );
        let history = chunk_ms / 80 * (head.config.attention_chunks - 1);
        let block = head.config.block;
        Ok(Self {
            model,
            block,
            encoder: super::encoder::Stream::new(block, history),
            samples: vec![0.; 241],
            frames: 0,
            mean: [0.; 128],
            m2: [0.; 128],
            previous: 0,
            finished: false,
            chunk_samples: chunk_ms * 16,
            hidden: vec![],
            ids: vec![],
            proposal: Default::default(),
        })
    }

    /// Push one chunk. A short chunk ends the utterance. Returns cumulative tokens.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn push(&mut self, pcm: &[f32]) -> Result<Draft> {
        futures_lite::future::block_on(self.push_async(pcm))
    }

    pub async fn push_async(&mut self, pcm: &[f32]) -> Result<Draft> {
        ensure!(
            !self.finished && (1..=self.chunk_samples).contains(&pcm.len()),
            "invalid or completed chunk"
        );
        ensure!(
            pcm.iter().all(|x| x.is_finite() && x.abs() <= 1.),
            "expected normalized mono PCM"
        );
        let n = pcm.len().div_ceil(160);
        ensure!(
            self.frames + n <= 3500,
            "start a new stream after 3500 frames"
        );
        self.finished = pcm.len() != self.chunk_samples;
        // First sample supplies pre-emphasis. End each 400-sample window at this hop.
        self.samples.extend_from_slice(pcm);
        let mut mel = self.model.features.log_mel(&self.samples, n, -1);
        self.samples.drain(..self.samples.len() - 241);
        for row in mel.chunks_exact_mut(128) {
            self.frames += 1;
            for (i, x) in row.iter_mut().enumerate() {
                let delta = *x as f64 - self.mean[i];
                self.mean[i] += delta / self.frames as f64;
                let centered = *x as f64 - self.mean[i];
                self.m2[i] += delta * centered;
                let var = self.m2[i] / self.frames.saturating_sub(1).max(1) as f64;
                *x = (centered / (var.sqrt() + 1e-5)) as f32;
            }
        }

        let hidden = self.model.encoder.chunk(
            &mut self.encoder,
            Tensor::from_data(TensorData::new(mel, [n, 128]), &self.model.device),
        );
        self.project_chunk(hidden).await
    }
    async fn project_chunk(&mut self, hidden: Tensor<2>) -> Result<Draft> {
        let new = self
            .model
            .draft
            .as_ref()
            .context("missing CTC head")?
            .project(
                hidden.clone(),
                &mut self.previous,
                #[cfg(all(feature = "online", target_arch = "wasm32"))]
                self.encoder.adapter.as_ref(),
            )
            .await?;
        self.proposal.extend(&new);
        self.ids.extend(new);
        self.hidden.push(hidden);
        Ok(Draft {
            block: self.block,
            ids: self.ids.clone(),
            text: self.model.text(&self.ids)?,
        })
    }

    /// Decoder candidates only. Do not commit them without verification.
    pub fn proposal_ids(&self) -> &[u32] {
        self.proposal.ids()
    }

    /// Last verified correction followed by any newly emitted CTC tokens.
    pub fn proposal_text(&self) -> Result<String> {
        self.model.text(self.proposal.ids())
    }

    /// Decode the growing prefix with fresh upper blocks and decoder caches.
    /// Width zero uses greedy decoding. Positive widths verify CTC proposals.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode(
        &mut self,
        language: Option<&str>,
        mode: TranscriptMode,
        width: usize,
    ) -> Result<super::Correction> {
        futures_lite::future::block_on(self.decode_async(language, mode, width))
    }

    pub async fn decode_async(
        &mut self,
        language: Option<&str>,
        mode: TranscriptMode,
        width: usize,
    ) -> Result<super::Correction> {
        ensure!(!self.hidden.is_empty(), "no audio yet");
        let encoded = self.model.encoder.suffix(
            Tensor::cat(self.hidden.clone(), 0),
            self.block,
            |_, _| Ok(()),
        )?;
        let result = self
            .model
            .verify_prefix(encoded, self.proposal.ids(), width, language, mode)
            .await?;
        // Recheck the previous correction against the next audio snapshot.
        // push() appends only the new CTC suffix. Nothing is irrevocably committed.
        self.proposal.replace(&self.ids, &result.ids);
        Ok(result)
    }

    /// Recompute the full-context encoder from the original PCM and verify
    /// the current proposal. No streaming hidden states enter the final pass.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn finalize(
        &self,
        pcm: &[f32],
        language: Option<&str>,
        mode: TranscriptMode,
        width: usize,
    ) -> Result<super::Correction> {
        futures_lite::future::block_on(self.finalize_async(pcm, language, mode, width))
    }

    pub async fn finalize_async(
        &self,
        pcm: &[f32],
        language: Option<&str>,
        mode: TranscriptMode,
        width: usize,
    ) -> Result<super::Correction> {
        let encoded = self
            .model
            .encoder
            .apply(self.model.mel(pcm)?, |_, _| Ok(()))?;
        self.model
            .verify_prefix(encoded, self.proposal.ids(), width, language, mode)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn optional_and_separate() {
        let mut meta = BTreeMap::from([("cohere_asr_v2.alignment.ctc_layer".into(), 8.into())]);
        assert_eq!(Config::parse(&meta).unwrap(), None);
        for (name, value) in [("block", 12), ("version", 1), ("blank", 0)] {
            if name != "block" {
                assert!(Config::parse(&meta).is_err());
            }
            meta.insert(format!("cohere_asr_v2.ctc.{name}"), value.into());
        }
        assert_eq!(
            Config::parse(&meta).unwrap(),
            Some(Config {
                block: 12,
                attention_chunks: 4,
                int8: true
            })
        );
        for (key, value) in [
            ("version", 2),
            ("block", 0),
            ("block", 25),
            ("blank", 14964),
            ("int8", 1),
            ("attention_chunks", 0),
        ] {
            let mut bad = meta.clone();
            bad.insert(format!("cohere_asr_v2.ctc.{key}"), value.into());
            assert!(Config::parse(&bad).is_err());
        }
    }
    #[test]
    fn repeats_need_a_blank() {
        assert_eq!(collapse(&[0, 9, 9, 0, 9, 70, 70, 0], &mut 0), [9, 9, 70]);
        let mut last = 9;
        assert_eq!(collapse(&[9, 0, 9], &mut last), [9]);
        assert!(collapse(&[0, 0], &mut last).is_empty());
    }

    #[test]
    #[cfg(feature = "cpu")]
    #[ignore = "set NANO_DRAFT_GGUF and NANO_DRAFT_WAV to a joint checkpoint and mono 16 kHz speech"]
    fn cpu_parity() -> Result<()> {
        let model = TranscribeNano::load(
            std::env::var("NANO_DRAFT_GGUF")?,
            &burn::tensor::Device::flex(),
        )?;
        let mut wav = hound::WavReader::open(std::env::var("NANO_DRAFT_WAV")?)?;
        let pcm = wav
            .samples::<i16>()
            .map(|x| x.map(|v| v as f32 / 32768.))
            .collect::<Result<Vec<_>, _>>()?;
        let lang = Some("en");
        let mode = TranscriptMode::Verbatim;
        let reference = model.transcribe(&pcm, lang, mode)?;
        let mut emitted = false;
        assert_eq!(
            reference,
            model.transcribe_with_draft(&pcm, lang, mode, |_| emitted = true)?
        );
        assert!(emitted);
        let mut stream = model.draft_stream(320)?;
        assert!(stream.decode(lang, mode, 0).is_err());
        let prompt = super::super::prompt(&model.tokenizer, lang, mode)?;
        for (i, chunk) in pcm.chunks(5120).enumerate() {
            stream.push(chunk)?;
            if (i + 1) % 4 != 0 && (i + 1) * 5120 < pcm.len() {
                continue;
            }
            let encoded = model.encoder.suffix(
                Tensor::cat(stream.hidden.clone(), 0),
                stream.block,
                |_, _| Ok(()),
            )?;
            let greedy = futures_lite::future::block_on(model.verify_prefix(
                encoded.clone(),
                &[],
                0,
                lang,
                mode,
            ))?;
            let proposed = stream.decode(lang, mode, 4)?;
            assert_eq!(proposed.ids, greedy.ids);
            assert_eq!(
                greedy.text,
                futures_lite::future::block_on(model.decode(encoded, &prompt))?
            );
        }
        assert_eq!(stream.finalize(&pcm, lang, mode, 4)?.text, reference);
        Ok(())
    }
}

#[cfg(all(feature = "online", target_arch = "wasm32"))]
#[path = "adapter_stream.rs"]
mod adapter_stream;
