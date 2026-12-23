//! Greedy speculative decoding. Only verified tokens enter the permanent KV prefix.
use super::*;

#[derive(Debug, Default, serde::Serialize)]
pub struct Correction {
    pub ids: Vec<u32>,
    pub text: String,
    pub decoder_ms: f64,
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
            rest = realign(rest, next, matched, &mut retry);
            pending.clear();
            pending.push(next);
        }
        result.decoder_ms = start.elapsed().as_secs_f64() * 1000.;
        result.text = self.text(&result.ids)?;
        Ok(result)
    }
}

// The verifier often inserts case or punctuation absent from CTC. Preserve
// the first unmatched candidate once. A later match resynchronizes deletions.
pub(super) fn realign<'a>(
    rest: &'a [u32],
    next: u32,
    matched: usize,
    retry: &mut bool,
) -> &'a [u32] {
    if let Some(i) = rest.iter().take(8).position(|&id| id == next) {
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
    assert_eq!(realign(&draft, 694, 0, &mut retry), draft);
    assert_eq!(realign(&draft, 604, 0, &mut retry), [9696, 9354]);
    assert_eq!(realign(&draft[2..], 13784, 2, &mut retry), [9696, 9354]);
}

impl Correction {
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
}
