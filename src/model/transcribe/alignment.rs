//! Nano's auxiliary heads and monotonic word alignment.
use super::layers::{Linear, Weights};
use anyhow::{Result, ensure};
use burn::tensor::{Int, Tensor, TensorData, activation, module, ops::ConvOptions};
use caseless::Caseless;
use serde::Serialize;
use tokenizers::Tokenizer;
use unicode_normalization::UnicodeNormalization;

pub(super) const CTC_LAYER: usize = 8;
pub(super) const BOUNDARY_LAYER: usize = 18;
pub(super) const BLANK: usize = 14964;

#[derive(Debug, Serialize)]
pub struct WordTimestamp {
    pub text: String,
    /// Inclusive start in seconds from the start of the clip.
    pub start: f64,
    /// Exclusive end in seconds.
    pub end: f64,
}

#[derive(Debug, Serialize)]
pub struct TimedTranscript {
    pub text: String,
    /// Japanese and Chinese use token pieces. Punctuation alone has no time.
    pub words: Vec<WordTimestamp>,
    /// Words with only byte fallback labels or insufficient audio frames.
    pub unaligned_words: Vec<String>,
    /// False when only CTC timing was feasible or there were no timed words.
    pub refined: bool,
}

pub(super) struct Heads {
    tokenizer: Tokenizer,
    ctc: Linear,
    encoder: Linear,
    subframes: Tensor<2>,
    mel: Conv,
    blocks: Vec<Block>,
    out: Conv,
}

struct Conv {
    weight: Tensor<3>,
    bias: Tensor<1>,
    dilation: usize,
}

impl Conv {
    fn load(w: &Weights, name: &str, shape: [usize; 3], dilation: usize) -> Result<Self> {
        Ok(Self {
            weight: w.get(&format!("{name}.weight"), shape)?,
            bias: w.get(&format!("{name}.bias"), [shape[0]])?,
            dilation,
        })
    }

    fn apply(&self, x: Tensor<3>) -> Tensor<3> {
        let padding = self.dilation * (self.weight.dims()[2] / 2);
        module::conv1d(
            x,
            self.weight.clone(),
            Some(self.bias.clone()),
            ConvOptions::new([1], [padding], [self.dilation], 1),
        )
    }
}

struct Block {
    scale: Tensor<1>,
    shift: Tensor<1>,
    conv: Conv,
    pointwise: Conv,
}

impl Block {
    fn apply(&self, x: Tensor<3>) -> Tensor<3> {
        // One group over all channels and unpadded time steps.
        let centered = x.clone() - x.clone().mean().reshape([1, 1, 1]);
        let std = (centered.clone().square().mean() + 1e-5).sqrt();
        let y = centered / std.reshape([1, 1, 1]) * self.scale.clone().reshape([1, 256, 1])
            + self.shift.clone().reshape([1, 256, 1]);
        x + self.pointwise.apply(activation::gelu(self.conv.apply(y)))
    }
}

impl Heads {
    pub fn load(w: &Weights, json: &str) -> Result<Self> {
        let tokenizer =
            Tokenizer::from_bytes(json.as_bytes()).map_err(anyhow::Error::from_boxed)?;
        ensure!(
            tokenizer.token_to_id("▁") == Some(BLANK as u32)
                && tokenizer
                    .get_vocab(true)
                    .values()
                    .all(|&id| id <= BLANK as u32),
            "incompatible Nano alignment vocabulary"
        );
        let p = "aux_ctc.boundary_head";
        let mut blocks = Vec::new();
        for (i, dilation) in [1, 2, 4, 8].into_iter().enumerate() {
            let prefix = format!("{p}.blocks.{i}");
            blocks.push(Block {
                scale: w.get(&format!("{prefix}.norm.weight"), [256])?,
                shift: w.get(&format!("{prefix}.norm.bias"), [256])?,
                conv: Conv::load(w, &format!("{prefix}.conv"), [256, 256, 5], dilation)?,
                pointwise: Conv::load(w, &format!("{prefix}.pw"), [256, 256, 1], 1)?,
            });
        }
        Ok(Self {
            tokenizer,
            ctc: w.linear("aux_ctc.heads.8.net.1", 768, BLANK + 1, true)?,
            encoder: w.linear(&format!("{p}.enc_proj"), 768, 256, true)?,
            subframes: w.get(&format!("{p}.sub"), [8, 256])?,
            mel: Conv::load(w, &format!("{p}.mel_proj"), [256, 128, 5], 1)?,
            blocks,
            out: Conv::load(w, &format!("{p}.out"), [2, 256, 1], 1)?,
        })
    }

    fn boundaries(&self, hidden: Tensor<2>, mel: Tensor<2>) -> Tensor<2> {
        let frames = mel.dims()[0];
        let steps = hidden.dims()[0];
        let projected = self.encoder.apply(hidden).reshape([steps, 1, 256])
            + self.subframes.clone().reshape([1, 8, 256]);
        let mut x = projected
            .reshape([steps * 8, 256])
            .slice([0..frames])
            .transpose()
            .unsqueeze::<3>()
            + self.mel.apply(mel.transpose().unsqueeze());
        for block in &self.blocks {
            x = block.apply(x);
        }
        self.out.apply(x).reshape([2, frames]).transpose()
    }

    pub async fn align(
        &self,
        decoder: &Tokenizer,
        text: String,
        language: Option<&str>,
        mel: Tensor<2>,
        ctc: Tensor<2>,
        boundary: Tensor<2>,
    ) -> Result<TimedTranscript> {
        let mut words = Vec::new();
        let mut labels = Vec::new();
        for word in split_words(decoder, &text, language)? {
            let folded: String = word.nfkc().default_case_fold().collect();
            let encoded = self
                .tokenizer
                .encode(folded, false)
                .map_err(anyhow::Error::from_boxed)?;
            let start = labels.len();
            // A byte sequence is not a series of spoken labels. Forcing
            // each byte onto its own frame displaces neighboring words.
            let mut fallback = false;
            for (&id, token) in encoded.get_ids().iter().zip(encoded.get_tokens()) {
                if id == BLANK as u32 {
                    continue;
                }
                if byte_piece(token).is_some() {
                    fallback = true;
                } else {
                    labels.push(id);
                }
            }
            if fallback || labels.len() > start {
                words.push((word, start, labels.len()));
            }
        }
        let mut result = TimedTranscript {
            text,
            words: vec![],
            unaligned_words: vec![],
            refined: false,
        };
        let steps = ctc.dims()[0];
        let frames = mel.dims()[0];
        let needed = labels.len() + labels.windows(2).filter(|p| p[0] == p[1]).count();
        if labels.is_empty() || needed > steps * 2 {
            result.unaligned_words = words.into_iter().map(|(word, ..)| word).collect();
            return Ok(result);
        }
        let words: Vec<_> = words
            .into_iter()
            .filter_map(|(word, start, end)| {
                if start == end {
                    result.unaligned_words.push(word);
                    None
                } else {
                    Some((word, start, end - 1))
                }
            })
            .collect();
        // Every path uses each frame once, so the common log-softmax
        // denominator cancels. Read only blank and target columns.
        let mut ids = vec![BLANK as i32];
        ids.extend(labels.iter().map(|&id| id as i32));
        let indices =
            Tensor::<1, Int>::from_data(TensorData::new(ids, [labels.len() + 1]), &ctc.device());
        let scores = self.ctc.apply(ctc).select(1, indices);
        let borders = self.boundaries(boundary, mel);
        let scores = scores.into_data_async().await?.try_to_vec::<f32>()?;
        let spans = viterbi(&scores, &labels, if needed > steps { 2 } else { 1 });
        let anchors: Vec<_> = words
            .iter()
            .map(|&(_, a, b)| (spans[a].0, spans[b].1))
            .collect();
        let borders = borders.into_data_async().await?.try_to_vec::<f32>()?;
        let refined = refine(&borders, &anchors);
        result.refined = refined.is_some();
        for ((text, ..), (a, b)) in words.into_iter().zip(refined.unwrap_or(anchors)) {
            result.words.push(WordTimestamp {
                text,
                start: a.min(frames) as f64 / 100.,
                end: b.min(frames) as f64 / 100.,
            });
        }
        Ok(result)
    }
}

fn byte_piece(token: &str) -> Option<u8> {
    let digits = token.strip_prefix("<0x")?.strip_suffix('>')?;
    (digits.len() == 2)
        .then(|| u8::from_str_radix(digits, 16).ok())
        .flatten()
}

fn mostly_han_or_kana(text: &str) -> bool {
    let letters = text.chars().filter(|c| c.is_alphabetic());
    let total = letters.clone().count();
    let count = letters
        .filter(|&c| {
            matches!(c as u32,
                0x3040..=0x30ff | 0x31f0..=0x31ff | 0x3400..=0x4dbf |
                0x4e00..=0x9fff | 0xf900..=0xfaff | 0xff66..=0xff9f |
                0x20000..=0x2ceaf | 0x2f800..=0x2fa1f
            )
        })
        .count();
    count * 2 > total
}

fn split_words(decoder: &Tokenizer, text: &str, language: Option<&str>) -> Result<Vec<String>> {
    let pieces =
        matches!(language, Some("ja" | "zh")) || (language.is_none() && mostly_han_or_kana(text));
    if !pieces {
        return Ok(text.split_whitespace().map(str::to_owned).collect());
    }
    let encoded = decoder
        .encode(text, false)
        .map_err(anyhow::Error::from_boxed)?;
    let mut words = Vec::new();
    let mut bytes = Vec::new();
    for piece in encoded.get_tokens() {
        if let Some(byte) = byte_piece(piece) {
            bytes.push(byte);
            continue;
        }
        words.extend(
            String::from_utf8_lossy(&bytes)
                .chars()
                .map(|c| c.to_string()),
        );
        bytes.clear();
        words.push(piece.replace('▁', " ").trim().to_owned());
    }
    words.extend(
        String::from_utf8_lossy(&bytes)
            .chars()
            .map(|c| c.to_string()),
    );
    Ok(words)
}

type Span = (usize, usize);

// Even states emit blank, odd states emit one target label. A transition
// across a blank is legal only between distinct labels.
fn viterbi(scores: &[f32], labels: &[u32], split: usize) -> Vec<Span> {
    let states = 2 * labels.len() + 1;
    let mut prev = vec![f64::NEG_INFINITY; states];
    let mut curr = prev.clone();
    prev[0] = 0.;
    let mut path = Vec::new();
    for row in scores.chunks_exact(labels.len() + 1) {
        for _ in 0..split {
            for s in 0..states {
                let mut from = s;
                if s > 0 && prev[s - 1] > prev[from] {
                    from = s - 1;
                }
                if s % 2 == 1
                    && s > 1
                    && labels[s / 2] != labels[s / 2 - 1]
                    && prev[s - 2] > prev[from]
                {
                    from = s - 2;
                }
                let col = if s % 2 == 0 { 0 } else { s / 2 + 1 };
                curr[s] = prev[from] + row[col] as f64;
                path.push((s - from) as u8);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
    }
    let mut s = states - 1;
    if prev[s - 1] >= prev[s] {
        s -= 1;
    }
    let mut spans = vec![(usize::MAX, 0); labels.len()];
    let hop = 8 / split;
    for (t, back) in path.chunks_exact(states).enumerate().rev() {
        if s % 2 == 1 {
            let span = &mut spans[s / 2];
            span.0 = t * hop;
            span.1 = span.1.max((t + 1) * hop);
        }
        s -= back[s] as usize;
    }
    spans
}

// Optimize starts and ends jointly in 10 ms units. A running maximum over
// eligible predecessors keeps each boundary search linear in its window.
fn refine(logits: &[f32], anchors: &[Span]) -> Option<Vec<Span>> {
    let frames = logits.len() / 2;
    let mut previous = vec![0.0f64];
    let mut offset = 0;
    let mut path = Vec::new();
    for &(start, end) in anchors {
        for (side, anchor) in [start, end].into_iter().enumerate() {
            let low = anchor.saturating_sub(48);
            let high = frames.min(anchor + 48);
            let mut values = Vec::new();
            let mut back = Vec::new();
            let mut best = f64::NEG_INFINITY;
            let mut index = 0;
            let mut next = 0;
            for t in low..=high {
                while next < previous.len() && offset + next + side * 6 <= t {
                    if previous[next] >= best {
                        best = previous[next];
                        index = offset + next;
                    }
                    next += 1;
                }
                let logit = logits[2 * t.min(frames - 1) + side] as f64;
                let score = logit.min(0.) - (-logit.abs()).exp().ln_1p();
                values.push(best + score - 0.05 * t.abs_diff(anchor) as f64);
                back.push(index);
            }
            if !values.iter().any(|v| v.is_finite()) {
                return None;
            }
            path.push((low, back));
            offset = low;
            previous = values;
        }
    }
    let mut pos = offset
        + (0..previous.len())
            .rev()
            .max_by(|&i, &j| previous[i].total_cmp(&previous[j]))?;
    let mut spans = Vec::new();
    for pair in path.chunks_exact(2).rev() {
        let end = pos;
        let start = pair[1].1[end - pair[1].0];
        spans.push((start, end));
        pos = pair[0].1[start - pair[0].0];
    }
    spans.reverse();
    Some(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_timing_for_han_and_kana() {
        assert!(mostly_han_or_kana("ロスB数。"));
        assert!(mostly_han_or_kana("很多人"));
        assert!(!mostly_han_or_kana("three 人"));
        assert!(!mostly_han_or_kana(""));
        assert_eq!(byte_piece("<0xE7>"), Some(231));
        assert_eq!(byte_piece("人"), None);
    }

    #[test]
    fn repeated_ctc_labels_need_a_blank() {
        let scores = [0., 5., 5., 8., 0., 0., 0., 5., 5.];
        assert_eq!(viterbi(&scores, &[9, 9], 1), [(0, 8), (16, 24)]);
    }

    #[test]
    fn fast_speech_can_split_frames() {
        let scores = [0., 2., 2., 0., 0., 0., 0., 5.];
        assert_eq!(viterbi(&scores, &[1, 2, 3], 2), [(0, 4), (4, 8), (8, 16)]);
    }

    #[test]
    fn boundaries_obey_duration_order_window_and_clip_end() {
        let mut scores = vec![-10.; 200];
        for (start, end) in [(3, 12), (12, 23), (88, 99)] {
            scores[2 * start] = 10.;
            scores[2 * end + 1] = 10.;
        }
        assert_eq!(
            refine(&scores, &[(0, 8), (16, 24), (88, 104)]).unwrap(),
            [(3, 12), (12, 23), (88, 100)]
        );
        assert!(refine(&scores[..20], &[(0, 4), (4, 8)]).is_none());
        assert_eq!(refine(&scores, &[(64, 72)]).unwrap(), [(88, 99)]);
    }
}
