//! Request-local draft context and batched greedy verification.
use super::*;
use crate::{
    model::{cohere::decode::graph_bound, decoder::capture_step},
    target::Target,
};
use burn::{
    backend::{Backend, BackendGraph, Dispatch},
    tensor::IntDType,
};

// Cloning shares GPU storage. Only the verifier changes projection policy,
// leaving prompt prefill and the caller's target untouched.
pub(in crate::model::cohere) fn verification_target(
    target: &NorthMiniCode,
) -> Option<NorthMiniCode> {
    let mut model = target.clone();
    model.lm_head.weight.as_mut()?.use_decode_matvec()?;
    for layer in &mut model.layers {
        let a = &mut layer.attn;
        for proj in [&mut a.q_proj, &mut a.k_proj, &mut a.v_proj, &mut a.o_proj] {
            proj.weight.as_mut()?.use_decode_matvec()?;
        }
        if let Some(d) = &mut layer.dense {
            for proj in [&mut d.gate, &mut d.up, &mut d.down] {
                proj.weight.as_mut()?.use_decode_matvec()?;
            }
        }
        if let Some(m) = &mut layer.moe {
            m.router.weight.as_mut()?.use_decode_matvec()?;
            for weight in [&mut m.gate_exps, &mut m.up_exps, &mut m.down_exps] {
                let w = weight.as_mut()?;
                w.use_decode_matvec()?;
            }
        }
    }
    Some(model)
}

pub(super) struct ContextCache {
    layers: Vec<KvPair>,
    slots: Tensor<2, Int>,
    rows: Tensor<2, Int>,
    zero: Tensor<2>,
}
impl ContextCache {
    pub(super) fn new(device: &Device, end: usize, width: usize, length: usize) -> Self {
        // Keep all speculative writes outside the committed history.
        let capacity = end.min(WINDOW) + width.max(length) - 1;
        let empty = || Tensor::zeros([KV, capacity, DIM], device);
        let rows = (0..2 * length)
            .map(|i| (i % length) as i32)
            .collect::<Vec<_>>();
        Self {
            layers: (0..5).map(|_| (empty(), empty())).collect(),
            slots: Tensor::<1, Int>::arange(0..capacity as i64, device)
                .cast(IntDType::I32)
                .reshape([1, capacity]),
            rows: Tensor::<2, Int>::from_data(TensorData::new(rows, [2 * length, 1]), device)
                .cast(IntDType::I32),
            zero: Tensor::zeros([2 * length, length], device),
        }
    }

    // Each layer projects the same fused target states. Graph writes are
    // deliberately in-place, so these rings must never leave the session.
    fn write(&self, model: &DSpark, taps: Tensor<2>, pos: Tensor<1, Int>) -> Vec<KvPair> {
        let n = taps.dims()[0];
        let capacity = self.slots.dims()[1];
        let x = norm(&linear(&taps, &model.fc), &model.hidden_norm);
        model
            .layers
            .iter()
            .zip(&self.layers)
            .map(|(layer, (k, v))| {
                let (k, v) = kernels::graph_cache_write(
                    linear(&x, &layer.k).reshape([1, n, KV * DIM]),
                    linear(&x, &layer.v).reshape([1, n, KV * DIM]),
                    k.clone().reshape([1, KV, capacity, DIM]),
                    v.clone().reshape([1, KV, capacity, DIM]),
                    pos.clone(),
                    50000.,
                );
                (
                    k.reshape([KV, capacity, DIM]),
                    v.reshape([KV, capacity, DIM]),
                )
            })
            .collect()
    }

    pub(super) fn append(&mut self, model: &DSpark, taps: Tensor<2>, pos: usize) {
        let pos = Tensor::<1, Int>::from_data([pos as i32], &model.device).cast(IntDType::I32);
        self.layers = self.write(model, taps, pos);
    }

    fn mask(&self, pos: Tensor<1, Int>) -> Tensor<3> {
        // Physical ring order is immaterial. Age 1 is the last committed
        // token. Exclude unwritten slots and apply the per-query left edge.
        let capacity = self.slots.dims()[1];
        let length = self.zero.dims()[1];
        let pos = pos.reshape([1, 1]);
        let age = (pos.clone() + (capacity as i32 - 1) - self.slots.clone())
            .remainder_scalar(capacity as i32)
            + 1;
        let invalid = age
            .clone()
            .greater(pos)
            .expand([2 * length, capacity])
            .bool_or((age + self.rows.clone()).greater_equal_scalar(WINDOW as i32));
        let mask = Tensor::zeros([2 * length, capacity], &self.zero.device())
            .mask_fill(invalid, f32::NEG_INFINITY);
        Tensor::cat(vec![mask, self.zero.clone()], 1).reshape([1, 2 * length, capacity + length])
    }
}

// Size the draft ring and graph buffers from the same request policy.
pub(super) struct Verification {
    graphs: bool,
    batched: Option<NorthMiniCode>,
    policy: Option<policy::Policy>,
    pub(super) width: usize,
}

impl Verification {
    pub(super) fn new(model: &DSpark, tokens: usize) -> Self {
        let device = &model.device;
        let graphs = Target::of(device) == Target::Cuda && model.target.uses_graphs(device);
        let batched = graphs.then(|| verification_target(model.target)).flatten();
        let policy = (batched.is_some() && model.adaptive && model.draft_length == BLOCK)
            .then(|| policy::Policy::new(tokens))
            .flatten();
        let width = if batched.is_none() {
            1
        } else {
            policy
                .as_ref()
                .map_or(model.verification_width, |p| p.max_width())
        };
        Self {
            graphs,
            batched,
            policy,
            width,
        }
    }
}

#[cfg(all(feature = "north-facet", feature = "cuda"))]
mod constraint;
#[cfg(all(feature = "north-facet", feature = "cuda"))]
pub use constraint::ConstrainedSession;

type Prediction = (Tensor<2, Int>, Option<Tensor<3>>);
// Mixed verification packs only open positions into the dense score
// tensor. A closed position has no dense fallback.
struct Verified {
    ids: Vec<u32>,
    scores: Option<Tensor<3>>,
    dense_rows: Option<Vec<Option<usize>>>,
}

struct Replay {
    graph: BackendGraph<Dispatch>,
    output: Prediction,
}
pub(super) struct Session<'a, 'm> {
    pub(super) keep_scores: bool,
    defer_selection: bool,
    defer_head: bool,
    draft: Option<Replay>,
    verifiers: [Option<Replay>; 4],
    policy: Option<policy::Policy>,
    width: usize,
    model: &'a DSpark<'m>,
    target: NorthCache,
    context: ContextCache,
    batched: Option<NorthMiniCode>,
    offsets: Tensor<1, Int>,
    token: Tensor<2, Int>,
    position: Tensor<1, Int>,
    noise: Option<Tensor<2, Int>>,
    graphs: bool,
    bound: usize,
    end: usize,
}

impl Drop for Session<'_, '_> {
    fn drop(&mut self) {
        if self.graphs {
            let _ = self.model.device.sync();
        }
    }
}

impl<'a, 'm> Session<'a, 'm> {
    pub(super) fn new(
        model: &'a DSpark<'m>,
        target: NorthCache,
        context: ContextCache,
        end: usize,
        verification: Verification,
    ) -> Result<Self> {
        let device = &model.device;
        let position =
            Tensor::<1, Int>::from_data([target.position as i32], device).cast(IntDType::I32);
        let token = Tensor::<2, Int>::from_data([[0i32]], device).cast(IntDType::I32);
        let Verification {
            graphs,
            batched,
            policy,
            width,
        } = verification;
        Ok(Self {
            keep_scores: false,
            defer_selection: false,
            defer_head: false,
            draft: None,
            verifiers: [const { None }; 4],
            policy,
            width,
            model,
            target,
            context,
            batched,
            offsets: Tensor::<1, Int>::arange(0..width as i64, device).cast(IntDType::I32),
            token,
            position,
            noise: if model.draft_length > 1 {
                Some(tokens(&[MASK; BLOCK][1..model.draft_length], device)?.cast(IntDType::I32))
            } else {
                None
            },
            graphs,
            bound: 0,
            end,
        })
    }

    pub(super) fn width(&self) -> usize {
        self.width
    }

    fn prepare_verifier(&mut self) -> Result<()> {
        let pos = self.target.position;
        if self.graphs && pos >= self.bound {
            // Keep the same partition sizes and cache growth as ordinary
            // graph decode. Never resize buffers still bound to a live graph.
            self.model.device.sync()?;
            self.verifiers = [const { None }; 4];
            self.bound = graph_bound(pos, self.end);
            self.model.target.prepare_graph_cache(
                &mut self.target,
                self.position.clone(),
                self.bound,
                false,
            );
            // Reserve space for every write even when the first row rejects
            // or reaches the capture boundary. Keep logical key counts fixed.
            let extra = self.width() - 1;
            if extra > 0 {
                for cache in self.target.layers.iter_mut().flatten() {
                    let required = cache.graph_keys + extra;
                    if cache.capacity < required {
                        (cache.k, cache.v) =
                            kernels::cache_resize(cache.k.clone(), cache.v.clone(), required, pos);
                        cache.capacity = required;
                    }
                }
            }
        }
        Ok(())
    }

    fn refresh(&mut self, id: u32, pos: usize) {
        (self.token, self.position) =
            kernels::refresh_inputs(self.token.clone(), self.position.clone(), id, pos);
    }

    // All graphs bind only session-owned mutable buffers. There is no
    // parallel use, and all consumers are submitted on this stream before
    // the next replay overwrites an output. Drop drains outstanding work.
    fn run(
        device: &Device,
        slot: &mut Option<Replay>,
        capture_only: bool,
        step: impl Fn() -> Prediction,
    ) -> Result<Prediction> {
        if slot.is_none() {
            // Compile/tune before capture. Every planning pass writes the
            // same current row, never advancing the live cache position.
            let _ = step().0.try_to_data()?;
            let (graph, output) = capture_step(device, step)?;
            *slot = Some(Replay { graph, output });
        }
        let replay = slot.as_ref().unwrap();
        if !capture_only {
            unsafe {
                Dispatch::graph_replay(device.as_dispatch(), &replay.graph)?;
            }
        }
        Ok(replay.output.clone())
    }

    pub(super) fn propose(
        &mut self,
        anchor: u32,
        stats: &mut Generation,
    ) -> Result<Tensor<2, Int>> {
        self.refresh(anchor, self.target.position);
        let step = || {
            self.model.propose(
                match &self.noise {
                    Some(noise) => Tensor::cat(vec![self.token.clone(), noise.clone()], 1),
                    None => self.token.clone(),
                },
                &self.position,
                &self.context.layers,
                (!self.graphs).then(|| self.context.mask(self.position.clone())),
                self.policy.is_some(),
            )
        };
        if self.graphs {
            stats.draft_replays += 1;
            Ok(Self::run(&self.model.device, &mut self.draft, false, || {
                (step(), None)
            })?
            .0)
        } else {
            Ok(step())
        }
    }

    fn verifier_inputs(
        token: &Tensor<2, Int>,
        offsets: &Tensor<1, Int>,
        length: usize,
        block: &Tensor<2, Int>,
        width: usize,
    ) -> Tensor<2, Int> {
        if width == 1 {
            token.clone()
        } else {
            // Recapture can split a batch at any row. Clamp padding
            // indices to the final proposal and discard them below.
            let indices = (offsets.clone().slice([0..width]) + token.clone().reshape([1]))
                .clamp_max(length as i32);
            block.clone().select(1, indices)
        }
    }

    fn predict(
        &mut self,
        block: &Tensor<2, Int>,
        id: u32,
        offset: usize,
        width: usize,
        capture_only: bool,
    ) -> Result<Prediction> {
        // A continuation is possible only after a fully accepted prefix,
        // so block[offset] is always the current anchor. Reuse the scalar
        // input as an offset for the verifier and as an ID for the drafter.
        let pos = self.target.position;
        self.refresh(if width > 1 { offset as u32 } else { id }, pos);
        let target = self.batched.as_ref().unwrap_or(self.model.target);
        let step = |cache: &mut NorthCache| {
            let ids = Self::verifier_inputs(
                &self.token,
                &self.offsets,
                self.model.draft_length,
                block,
                width,
            );
            let (x, taps) = self.model.target_forward(target, ids, cache);
            let _ = self.context.write(self.model, taps, self.position.clone());
            let logits = if self.defer_head {
                // Only rows reached by the verifier need a vocabulary projection.
                crate::model::cohere::prefill::input_norm(x, &target.final_norm)
            } else {
                target.logits(x)
            };
            // In device-constrained sessions these slots are only shape
            // placeholders. Each reachable row is reduced after masking.
            let predictions = if self.defer_selection {
                // Depend on the output so Fusion drains the entire graph on warmup.
                logits
                    .clone()
                    .slice([0..1, 0..width, 0..1])
                    .reshape([1, width])
                    .equal_elem(0.)
                    .int()
            } else {
                logits.clone().argmax(2).reshape([1, width])
            };
            // Adaptive sessions already have the draft IDs. Fixed sessions
            // read them alongside the predictions in the same transfer.
            let ids = if self.policy.is_some() {
                predictions
            } else {
                Tensor::cat(vec![predictions, block.clone()], 1)
            };
            (ids, self.keep_scores.then_some(logits))
        };
        if self.graphs {
            Self::run(
                &self.model.device,
                &mut self.verifiers[width.ilog2() as usize],
                capture_only,
                || step(&mut self.target.clone()),
            )
        } else {
            Ok(step(&mut self.target))
        }
    }

    pub(super) fn verify(
        &mut self,
        block: &Tensor<2, Int>,
        anchor: &mut u32,
        stats: &mut Generation,
        limit: usize,
        stop: &[u32],
        filter: &mut Option<&mut dyn TokenFilter>,
    ) -> Result<bool> {
        self.verify_with(
            block,
            anchor,
            stats,
            limit,
            None,
            |_, _, _, _| Ok(None),
            |id, row, scores| Ok(filtered(filter,id,scores,row)?.filter(|id| !stop.contains(id))),
        )
    }

    fn verify_with(
        &mut self,
        block: &Tensor<2, Int>,
        anchor: &mut u32,
        stats: &mut Generation,
        limit: usize,
        screened: Option<(&[u32], usize)>,
        mut project: impl FnMut(&mut Self, usize, usize, usize) -> Result<Option<Verified>>,
        mut select: impl FnMut(u32, usize, Option<&Tensor<3>>) -> Result<Option<u32>>,
    ) -> Result<bool> {
        let n = self.model.draft_length.min(limit - stats.tokens.len());
        stats.proposed += n;
        // An informed first replay needs the current scores. Transfer just
        // one small packet per draft, never one per row or routed layer.
        let loaded;
        let (packet, n) = if let Some((packet, valid)) = screened {
            // A rejected draft token still needs a target correction.
            // Treat that position as the bonus row of a shorter draft.
            (Some(packet), valid.min(n))
        } else {
            loaded = self
                .policy
                .as_ref()
                .map(|_| token_ids(block.clone()))
                .transpose()?;
            (loaded.as_deref(), n)
        };
        let mut i = 0;
        while i <= n {
            self.prepare_verifier()?;
            let pos = self.target.position;
            let width = if let (Some(policy), Some(packet)) = (&self.policy, &packet) {
                let widths = policy.widths();
                let rows = (n + 1 - i)
                    .min(limit - stats.tokens.len())
                    .min(self.bound - pos);
                let width = policy.choose(&packet[1 + BLOCK..], i, i + rows);
                // Graph planning writes only speculative rows. All graphs
                // bind the same live cache and draft until the next bound.
                if self.verifiers.iter().all(Option::is_none) {
                    for &w in widths {
                        let _ = self.predict(block, *anchor, i, w, true)?;
                    }
                }
                width
            } else {
                self.width()
            };
            let count = width.min(n + 1 - i).min(limit - stats.tokens.len());
            let Verified {
                ids,
                scores,
                dense_rows,
            } = match project(self, i, width, count)? {
                Some(batch) => batch,
                None => {
                    let (picks, scores) = self.predict(block, *anchor, i, width, false)?;
                    Verified {
                        ids: token_ids(picks)?,
                        scores,
                        dense_rows: None,
                    }
                }
            };
            stats.verifier_replays += usize::from(self.graphs);
            stats.verification_counts[width.ilog2() as usize] += 1;
            let (predictions, extra) = ids.split_at(width);
            let block_ids = packet.unwrap_or(extra);
            debug_assert_eq!(block_ids[i], *anchor);
            let draft = &block_ids[1..=n];
            // At most one bonus prediction follows the remaining proposals.
            // Recapture at exactly the same position as ordinary graph decode.
            let count = if self.graphs {
                predictions.len().min(n + 1 - i).min(self.bound - pos)
            } else {
                1
            };
            let before = stats.tokens.len();
            let action =
                commit(
                    stats,
                    draft,
                    i,
                    &predictions[..count],
                    limit,
                    |row, id| match &dense_rows {
                        None => select(id, row, scores.as_ref()),
                        Some(map) => match map[row] {
                            Some(j) => select(id, j, scores.as_ref()),
                            None => select(id, row, None),
                        },
                    },
                )?;
            let committed = stats.tokens.len() - before;
            if let Some(policy) = self.policy.as_mut() {
                policy.observe(i, draft, &stats.tokens[before..]);
            }
            if self.graphs {
                self.target.position += committed;
            }
            *anchor = *stats.tokens.last().expect("anchor already emitted");
            match action {
                Action::Stop => return Ok(false),
                Action::Draft => return Ok(true),
                Action::Continue => i += committed,
            }
        }
        Ok(true)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Action {
    Stop,
    Draft,
    Continue,
}

// Every token emitted comes from the verifier. A mismatch or bonus token
// starts a new block and invalidates any remaining lookahead.
fn commit(
    stats: &mut Generation,
    draft: &[u32],
    offset: usize,
    predictions: &[u32],
    limit: usize,
    mut select: impl FnMut(usize, u32) -> Result<Option<u32>>,
) -> Result<Action> {
    for (i, &candidate) in predictions.iter().enumerate() {
        let Some(id) = select(i, candidate)? else {
            return Ok(Action::Stop);
        };
        stats.tokens.push(id);
        let index = offset + i;
        let matched = draft.get(index) == Some(&id);
        stats.compared += usize::from(index < draft.len());
        if matched {
            stats.accepted += 1;
            stats.accepted_by_position[index] += 1;
        }
        if stats.tokens.len() == limit {
            return Ok(Action::Stop);
        }
        if !matched {
            return Ok(Action::Draft);
        }
    }
    Ok(Action::Continue)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn commit(
        stats: &mut Generation,
        draft: &[u32],
        offset: usize,
        predictions: &[u32],
        limit: usize,
        stop: &[u32],
    ) -> Action {
        super::commit(stats, draft, offset, predictions, limit, |_, id| {
            Ok((!stop.contains(&id)).then_some(id))
        })
        .unwrap()
    }

    #[test]
    fn only_parse_committed_rows() -> Result<()> {
        let mut stats = Generation::default();
        let action = super::commit(&mut stats, &[1, 2, 3], 0, &[4, 2, 3], 10, |row, _| {
            assert_eq!(row, 0);
            Ok(Some(5))
        })?;
        assert_eq!(action, Action::Draft);
        assert_eq!(stats.tokens, [5]);
        Ok(())
    }

    #[test]
    fn rejection_discards_lookahead_and_keeps_the_correction() {
        let mut stats = Generation::default();
        assert_eq!(
            commit(&mut stats, &[1, 2], 0, &[3, 2], 10, &[]),
            Action::Draft
        );
        assert_eq!(stats.tokens, [3]);
        assert_eq!(
            commit(&mut stats, &[4, 5], 0, &[4, 6], 10, &[]),
            Action::Draft
        );
        assert_eq!(stats.tokens, [3, 4, 6]);
        assert_eq!(stats.accepted, 1);
        assert_eq!(stats.compared, 3);
    }

    #[test]
    fn complete_prefix_bonus_stop_and_limit() {
        let mut stats = Generation::default();
        assert_eq!(
            commit(&mut stats, &[1, 2, 3], 0, &[1, 2], 10, &[]),
            Action::Continue
        );
        assert_eq!(
            commit(&mut stats, &[1, 2, 3], 2, &[3, 4], 10, &[]),
            Action::Draft
        );
        assert_eq!(
            commit(&mut stats, &[5, 6], 0, &[5, 6], 10, &[5]),
            Action::Stop
        );
        assert_eq!(stats.tokens, [1, 2, 3, 4]);
        assert_eq!(stats.accepted, 3);
        assert_eq!(stats.compared, 3);
        assert_eq!(stats.accepted_by_position, [1, 1, 1, 0, 0, 0, 0]);
        assert_eq!(
            commit(&mut stats, &[5, 6], 0, &[5, 6], 5, &[]),
            Action::Stop
        );
        assert_eq!(stats.tokens, [1, 2, 3, 4, 5]);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn ring_mask_excludes_stale_slots_and_keeps_bidirectional_block() {
        let device = Device::cuda(0);
        for length in [1, 3, 5, 7] {
            let cache = ContextCache::new(&device, WINDOW + 200, 8, length);
            let capacity = cache.slots.dims()[1];
            for pos in [42, WINDOW - 1, WINDOW, WINDOW + 3] {
                let cursor = Tensor::<1, Int>::from_data([pos as i32], &device).cast(IntDType::I32);
                let data = cache.mask(cursor).into_data().try_to_vec::<f32>().unwrap();
                for (i, row) in data.chunks_exact(capacity + length).enumerate() {
                    let mut expected = vec![f32::NEG_INFINITY; capacity];
                    for key in (pos + i % length + 1).saturating_sub(WINDOW)..pos {
                        expected[key % capacity] = 0.;
                    }
                    assert_eq!(&row[..capacity], expected);
                    assert_eq!(&row[capacity..], vec![0.; length]);
                }
            }
        }
    }
}
