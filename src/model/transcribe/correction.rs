//! Greedy speculative decoding. Only verified tokens enter the permanent KV prefix.
use super::*;

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Correction {
    pub ids: Vec<u32>,
    pub text: String,
    pub decoder_ms: f64,
    pub graph_passes: usize,
    pub low_acceptance: bool,
    pub greedy_tail: usize,
    pub passes: usize,
    pub accepted: usize,
    pub proposed: usize,
}

impl TranscribeNano {
    pub(super) async fn verify_prefix(
        &self,
        encoded: Tensor<2>,
        draft: &[u32],
        width: usize,
        language: Option<&str>,
        mode: TranscriptMode,
    ) -> Result<Correction> {
        ensure!(width <= 64, "maximum verification width is 64");
        let start = web_time::Instant::now();
        let audio = self.bridge.apply(encoded);
        let mut pending = prompt(&self.tokenizer, language, mode)?;
        #[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
        if width == 4 && !draft.is_empty() {
            if let Some(mut result) =
                layers::webgraph::verify(self, audio.clone(), &pending, draft).await?
            {
                result.decoder_ms = start.elapsed().as_secs_f64() * 1000.;
                result.text = self.text(&result.ids)?;
                return Ok(result);
            }
        }
        let mut caches: Vec<_> = self
            .layers
            .iter()
            .map(|layer| Cache {
                audio: layer.cross.keys_values(audio.clone(), None),
                history: None,
            })
            .collect();
        let mut result = Correction::default();
        let mut pos = 0;
        let mut rest = draft;
        let mut retry = false;
        while pos + pending.len() <= 511 {
            let n = width.min(rest.len()).min(511 - pos - pending.len());
            let skip = pending.len() - 1;
            pending.extend_from_slice(&rest[..n]);
            let len = pending.len();
            let end = pos + len;
            let mask = (len > 1).then(|| {
                let mut values = vec![0f32; len * end];
                for (i, row) in values.chunks_exact_mut(end).enumerate() {
                    row[pos + i + 1..].fill(f32::NEG_INFINITY);
                }
                Tensor::from_data(TensorData::new(values, [1, len, end]), &self.device)
            });
            let tables = rope_tables(pos, len, 128, 10000., &self.device);
            let mut x = self.embedding.embeddings(&pending, &self.device)?;
            for (layer, cache) in self.layers.iter().zip(&mut caches) {
                x = layer.step(x, &tables, cache, mask.as_ref());
            }
            let predictions = self
                .embedding
                .apply(self.norm.apply(x.slice([skip..len, 0..1024])))
                .argmax(1)
                .into_data_async()
                .await?
                .try_into_vec_as::<i32>()?;
            result.passes += 1;
            result.proposed += n;
            let Some((matched, next)) = result.commit(&rest[..n], &predictions) else {
                break;
            };
            // Drop speculative keys from the first mismatching input onward.
            pos += skip + 1 + matched;
            if pos < end {
                for cache in &mut caches {
                    cache.history = cache.history.take().map(|(k, v)| {
                        (
                            k.slice([0..4, 0..pos, 0..128]),
                            v.slice([0..4, 0..pos, 0..128]),
                        )
                    });
                }
            }
            rest = &rest[matched..];
            rest = realign(rest, &result.ids, matched, &mut retry);
            pending.clear();
            pending.push(next);
        }
        result.decoder_ms = start.elapsed().as_secs_f64() * 1000.;
        result.text = self.text(&result.ids)?;
        Ok(result)
    }
}

// A single common token can occur again just beyond a substitution. Only
// skip up to two candidates on that evidence. For a longer deletion, wait
// for the next verified token to confirm the pair before skipping ahead.
pub(super) fn realign<'a>(
    rest: &'a [u32],
    verified: &[u32],
    matched: usize,
    retry: &mut bool,
) -> &'a [u32] {
    let next = verified[verified.len() - 1];
    let local = rest.iter().take(3).position(|&id| id == next);
    let anchor = local.or_else(|| {
        if !*retry || matched > 0 || verified.len() < 2 {
            return None;
        }
        rest.windows(2)
            .take(8)
            .position(|pair| pair == &verified[verified.len() - 2..])
            .map(|i| i + 1)
    });
    if let Some(i) = anchor {
        *retry = false;
        &rest[i + 1..]
    } else if matched > 0 || !*retry {
        *retry = true;
        rest
    } else {
        &rest[rest.len().min(1)..]
    }
}

#[test]
fn retain_suffix_after_insertion_and_deletion() {
    let mut retry = false;
    let draft = [591, 604, 9696, 9354];
    assert_eq!(realign(&draft, &[694], 0, &mut retry), draft);
    assert_eq!(realign(&draft, &[694, 604], 0, &mut retry), [9696, 9354]);
    assert_eq!(realign(&draft[2..], &[13784], 2, &mut retry), [9696, 9354]);
}

#[test]
fn substitution_before_a_repeated_word() {
    // "a steady as large" vs "as steady as large"
    let draft = [512, 2220, 1438, 630, 3040];
    let mut retry = false;
    let rest = realign(&draft, &[630], 3, &mut retry);
    assert_eq!(rest, draft);
    assert_eq!(realign(rest, &[630, 2220], 0, &mut retry), &draft[2..]);
}

#[test]
fn distant_pair_can_restore_alignment() {
    let draft = [10, 11, 12, 13, 14, 15, 16];
    let mut retry = false;
    let rest = realign(&draft, &[14], 0, &mut retry);
    assert_eq!(rest, draft);
    assert_eq!(realign(rest, &[14, 15], 0, &mut retry), [16]);
}

impl Correction {
    // Allow a short mismatch at onset before giving up on the draft.
    #[cfg(any(test, all(target_arch = "wasm32", feature = "webgpu")))]
    pub(super) fn fallback_due(&self) -> bool {
        self.graph_passes >= 4 && 4 * self.accepted < 3 * self.graph_passes
    }
    /// Longest common subsequence, counting each draft position at most once.
    /// Diagnostic only. Future tokens never enter the online verifier.
    pub fn ordered_matches(&self, draft: &[u32]) -> usize {
        let mut row = vec![0; self.ids.len() + 1];
        for token in draft {
            let mut diagonal = 0;
            for (i, id) in self.ids.iter().enumerate() {
                let above = row[i + 1];
                row[i + 1] = if token == id {
                    diagonal + 1
                } else {
                    above.max(row[i])
                };
                diagonal = above;
            }
        }
        row[self.ids.len()]
    }
    pub(super) fn commit(
        &mut self,
        candidates: &[u32],
        predictions: &[i32],
    ) -> Option<(usize, u32)> {
        debug_assert_eq!(predictions.len(), candidates.len() + 1);
        for (i, &p) in predictions.iter().enumerate() {
            let id = p as u32;
            if id == 3 {
                return None;
            }
            self.ids.push(id);
            if candidates.get(i) != Some(&id) {
                return Some((i, id));
            }
            self.accepted += 1;
        }
        unreachable!()
    }
}

#[test]
fn discard_unverified_predictions() {
    let mut result = Correction::default();
    assert_eq!(result.commit(&[8, 9, 10], &[8, 12, 10, 7]), Some((1, 12)));
    assert_eq!(result.commit(&[10], &[10, 6]), Some((1, 6)));
    assert_eq!(result.commit(&[9], &[3, 8]), None);
    assert_eq!(result.ids, [8, 12, 10, 6]);
    assert_eq!(result.accepted, 2);
    assert_eq!(result.ordered_matches(&[8, 8, 10, 9, 6]), 3);
}

#[test]
fn tolerate_startup_mismatches_then_switch_on_low_yield() {
    let mut c = Correction {
        graph_passes: 3,
        ..Default::default()
    };
    assert!(!c.fallback_due());
    c.graph_passes = 4;
    assert!(c.fallback_due());
    c.accepted = 3;
    assert!(!c.fallback_due());
    c.graph_passes = 5;
    assert!(c.fallback_due());
}
