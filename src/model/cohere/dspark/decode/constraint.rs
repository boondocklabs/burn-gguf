//! Reusable CUDA draft and target graphs for constrained decoding.
use super::*;
use crate::model::cohere::schema::constraint::{
    ConstrainedOutput, ConstraintCursor, ProjectionPlanner, ProjectionStats, TokenConstraint,
};
pub struct ConstrainedSession<'a, 'm, C: TokenConstraint> {
    reference_graphs: [Option<(BackendGraph<Dispatch>, Tensor<2>)>; 4],
    batch_references: bool,
    pub projection: ProjectionStats,
    inner: Session<'a, 'm>,
    grammar: &'a C,
    chunk: usize,
    screen: bool,
    shortened: usize,
    pub semantic_batches: usize,
    pub semantic_checks: usize,
}

// Constrained sessions reserve the whole target cache up front. The draft
// output, offsets, position and context buffers stay bound for all replays.
fn reference_hidden(
    s: &Session<'_, '_>,
    block: &Tensor<2, Int>,
    width: usize,
    slot: &mut Option<(BackendGraph<Dispatch>, Tensor<2>)>,
) -> Result<Tensor<2>> {
    let target = s.batched.as_ref().unwrap();
    if slot.is_none() {
        // Keep the full output head out of this graph. The
        // same hidden output feeds every closed reference.
        let step = || {
            let (x, taps) = s.model.target_forward(
                target,
                Session::verifier_inputs(&s.token, &s.offsets, s.model.draft_length, block, width),
                &mut s.target.clone(),
            );
            let _ = s.context.write(s.model, taps, s.position.clone());
            crate::model::cohere::prefill::input_norm(x, &target.final_norm).reshape([width, H])
        };
        let _ = step().try_to_data()?;
        *slot = Some(capture_step(&s.model.device, step)?);
    }
    let (graph, hidden) = slot.as_ref().unwrap();
    // Safety: the session owns stable input, target KV and
    // context buffers. Projection reads back before next replay.
    unsafe {
        Dispatch::graph_replay(s.model.device.as_dispatch(), graph)?;
    }
    Ok(hidden.clone())
}

fn select<C: TokenConstraint>(
    projector: Option<&NorthMiniCode>,
    grammar: &C,
    semantics: &mut C::Cursor,
    bytes: &mut Vec<u8>,
    rejected: &mut usize,
    id: u32,
    row: usize,
    scores: Option<&Tensor<3>>,
) -> Result<Option<u32>> {
    let selected = if grammar.device_selection()
        && let Some(logits) = scores
    {
        let scores = if let Some(target) = projector {
            let ids = grammar.projection_ids(semantics)?;
            crate::model::cohere::schema::constraint::project_row(
                target
                    .lm_head
                    .weight
                    .as_ref()
                    .context("missing target head")?,
                target.logit_scale,
                V,
                logits
                    .clone()
                    .slice([0..1, row..row + 1, 0..H])
                    .reshape([1, H]),
                ids,
                grammar.compact_projection(),
            )?
        } else {
            logits
                .clone()
                .slice([0..1, row..row + 1, 0..V])
                .reshape([V])
        };
        grammar.select_device(semantics, bytes, rejected, scores)?
    } else {
        grammar.select(semantics, bytes, rejected, Some(id), || {
            Ok(scores
                .context("missing target scores")?
                .clone()
                .slice([0..1, row..row + 1, 0..V])
                .try_to_data()?
                .try_to_vec::<f32>()?)
        })?
    };
    ensure!(
        selected.is_none_or(|candidate| (candidate as usize) < V),
        "adapter token outside vocabulary"
    );
    ensure!(
        scores.is_some() || selected == Some(id),
        "adapter changed a projected token"
    );
    Ok(selected)
}

impl<'a, 'm, C: TokenConstraint> ConstrainedSession<'a, 'm, C> {
    pub fn capacity(&self) -> usize {
        self.inner.end
    }
    /// Capacity includes prompt and continuation. Reuse across requests
    /// with the same DSpark configuration and private KV rings.
    pub fn new(model: &'a DSpark<'m>, grammar: &'a C, capacity: usize) -> Result<Self> {
        ensure!(
            (2..=model.target.context.min(65536)).contains(&capacity),
            "invalid constrained capacity"
        );
        let verification = Verification::new(model, capacity - 1);
        ensure!(
            verification.graphs && verification.batched.is_some(),
            "expected CUDA graph target with packed decode"
        );
        let width = verification.width;
        let reserve = grammar.rewind_capacity();
        ensure!(reserve <= 256, "excessive rewind reserve");
        let chunk = model
            .target
            .prefill_chunk_size(capacity)
            .min(capacity)
            .min(WINDOW);
        let mut target = model.target.new_cache();
        for (layer, slot) in model.target.layers.iter().zip(&mut target.layers) {
            *slot = Some(layer.attn.empty_graph_cache(
                capacity + width - 1,
                chunk.max(width) + reserve,
                &model.device,
            ));
        }
        let context = ContextCache::new(
            &model.device,
            capacity,
            width.max(model.draft_length) + reserve,
            model.draft_length,
        );
        let mut inner = Session::new(model, target, context, capacity, verification)?;
        inner.keep_scores = true;
        inner.defer_selection = grammar.device_selection();
        inner.defer_head = grammar.indexed_projection();
        ensure!(
            !inner.defer_head || (inner.defer_selection && !grammar.has_references()),
            "incompatible projection planners"
        );
        inner.bound = capacity;
        model.target.prepare_graph_cache(
            &mut inner.target,
            inner.position.clone(),
            capacity,
            false,
        );
        Ok(Self {
            reference_graphs: [const { None }; 4],
            batch_references: true,
            projection: ProjectionStats::default(),
            inner,
            grammar,
            chunk,
            screen: false,
            shortened: 0,
            semantic_batches: 0,
            semantic_checks: 0,
        })
    }

    /// Keep drafting across typed constant references (default). Disable
    /// to force scalar target replay for each closed position.
    pub fn with_batched_references(mut self, enabled: bool) -> Self {
        self.batch_references = enabled;
        self
    }

    /// Check adaptive proposals before choosing verifier widths. This can
    /// shorten invalid drafts at the cost of lexing uncommitted prefixes.
    pub fn with_draft_screening(mut self, enabled: bool) -> Self {
        self.screen = enabled;
        self
    }

    /// Draft blocks shortened by prefix checks or possible stops on the last request.
    pub fn shortened_blocks(&self) -> usize {
        self.shortened
    }

    /// Greedy constrained generation with DSpark proposals and target verification.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        limit: usize,
    ) -> Result<(ConstrainedOutput, Generation)> {
        self.run(prompt, limit, true)
    }

    pub fn run(
        &mut self,
        prompt: &[u32],
        limit: usize,
        draft: bool,
    ) -> Result<(ConstrainedOutput, Generation)> {
        let s = &mut self.inner;
        // Clone shares the packed weight storage across verifier callbacks.
        let projector = s.defer_head.then(|| s.batched.as_ref().unwrap().clone());
        ensure!(
            !prompt.is_empty()
                && prompt.len() < s.end
                && prompt.iter().all(|&id| (id as usize) < V)
                && limit > 0,
            "invalid constrained prompt or limit"
        );
        let mut limit = limit.min(s.end - prompt.len());
        if s.policy.is_some() {
            s.policy = policy::Policy::new(s.end - 1);
        }
        // Same prompt boundary as NorthSchemaSession. Only the prefix
        // uses FP8. The final input is decoded by the scalar graph.
        let (&last, prefix) = prompt.split_last().unwrap();
        let mut anchor = last;
        let mut prefill = s.target.clone();
        prefill.position = 0;
        for chunk in prefix.chunks(self.chunk) {
            let pos = prefill.position;
            let outputs =
                s.model
                    .target
                    .prefill_graph_chunk(chunk, &s.model.device, &mut prefill, &TAPS)?;
            let taps = Tensor::cat(outputs, 2).reshape([chunk.len(), H * TAPS.len()]);
            s.context.append(s.model, taps, pos);
        }
        s.target.position = prefix.len();
        let mut stats = Generation {
            verification_width: s.width(),
            ..Default::default()
        };
        let mut bytes = vec![];
        let mut rejected = 0;
        let mut semantics = self.grammar.cursor(&s.model.device)?;
        self.shortened = 0;
        self.projection = ProjectionStats::default();
        let mut stopped = false;
        let mut high_water = 0;
        while stats.tokens.len() < limit {
            if stopped {
                let Some(keep) = self.grammar.take_rewind(&mut semantics) else {
                    break;
                };
                let removed = stats.tokens.len().saturating_sub(keep);
                high_water = high_water.max(stats.tokens.len());
                ensure!(
                    high_water.saturating_sub(keep) <= self.grammar.rewind_capacity(),
                    "rewind exceeds retained KV history"
                );
                ensure!(
                    (1..=self.grammar.rewind_capacity()).contains(&removed),
                    "invalid constraint rewind"
                );
                // Absolute positions mask stale suffixes. The extra ring slots
                // protect the earlier window even after a full verifier write.
                limit -= removed;
                stats.tokens.truncate(keep);
                s.target.position = prefix.len() + keep;
                anchor = stats.tokens.last().copied().unwrap_or(last);
                stopped = false;
            }
            if (!self.batch_references || !draft)
                && let Some(choices) = self.grammar.choices(&bytes)
            {
                s.refresh(anchor, s.target.position);
                let hidden = reference_hidden(s, &s.token, 1, &mut self.reference_graphs[0])?;
                let target = s.batched.as_ref().unwrap();
                let id = choices.project(target, hidden.clone(), &mut self.projection)?;
                let selected = self
                    .grammar
                    .select(&mut semantics, &mut bytes, &mut rejected, Some(id), || {
                        anyhow::bail!("invalid projected reference")
                    })?
                    .context("unexpected reference stop")?;
                ensure!(selected == id, "adapter changed a projected token");
                stats.verifier_replays += 1;
                stats.verification_counts[0] += 1;
                stats.tokens.push(id);
                s.target.position += 1;
                anchor = id;
            } else if stats.tokens.is_empty() || !draft {
                let (picks, scores) = s.predict(&s.token.clone(), anchor, 0, 1, false)?;
                let id = token_ids(picks)?[0];
                stats.verifier_replays += 1;
                stats.verification_counts[0] += 1;
                let Some(id) = select(
                    projector.as_ref(),
                    self.grammar,
                    &mut semantics,
                    &mut bytes,
                    &mut rejected,
                    id,
                    0,
                    scores.as_ref(),
                )?
                else {
                    stopped = true;
                    continue;
                };
                stats.tokens.push(id);
                s.target.position += 1;
                anchor = id;
            } else {
                let block = s.propose(anchor, &mut stats)?;
                stats.blocks += 1;
                let packet = if self.grammar.rewind_capacity() != 0
                    || (self.screen && s.policy.is_some())
                    || self.grammar.has_references()
                {
                    Some(token_ids(block.clone())?)
                } else {
                    None
                };
                let plan = packet
                    .as_ref()
                    .filter(|_| self.batch_references && self.grammar.has_references())
                    .map(|p| {
                        let n = s.model.draft_length.min(limit - stats.tokens.len());
                        self.grammar.plan(&bytes, &p[1..=n])
                    });
                let mut checked = Vec::new();
                let preview = if self.grammar.rewind_capacity() != 0 {
                    let n = s.model.draft_length.min(limit - stats.tokens.len());
                    self.grammar
                        .preview(&mut semantics, &packet.as_ref().unwrap()[1..=n])?
                } else {
                    usize::MAX
                };
                let screened = packet.as_deref().map(|p| {
                    let n = s.model.draft_length.min(limit - stats.tokens.len());
                    let mut valid = plan.as_ref().map_or_else(
                        || self.grammar.before_reference(&bytes, &p[1..=n]),
                        |p| p.proposals(),
                    );
                    if self.screen && s.policy.is_some() {
                        checked = self.grammar.screen(&bytes, &p[1..=valid]);
                        valid = checked.len().min(valid);
                    }
                    valid = valid.min(preview);
                    self.shortened += usize::from(valid < n);
                    (p, valid)
                });
                let mut offset = 0;
                if !s.verify_with(
                    &block,
                    &mut anchor,
                    &mut stats,
                    limit,
                    screened,
                    |s, start, width, count| {
                        let Some(plan) = plan.as_ref().filter(|p| p.active(start, count)) else {
                            return Ok(None);
                        };
                        let id = if width == 1 {
                            packet.as_ref().unwrap()[start]
                        } else {
                            start as u32
                        };
                        s.refresh(id, s.target.position);
                        let hidden = reference_hidden(
                            s,
                            &block,
                            width,
                            &mut self.reference_graphs[width.ilog2() as usize],
                        )?;
                        let (ids, map, scores) = plan.project(
                            s.batched.as_ref().unwrap(),
                            hidden,
                            start,
                            count,
                            &mut self.projection,
                        )?;
                        Ok(Some(Verified {
                            ids,
                            scores,
                            dense_rows: Some(map),
                        }))
                    },
                    |id, row, scores| {
                        // All preceding proposals matched. Reuse their lexical
                        // checks, but never reuse one after a target mismatch.
                        let index = offset;
                        offset += 1;
                        if !self.grammar.device_selection()
                            && !semantics.enabled()
                            && let Some((p, _)) = screened
                            && index < checked.len()
                            && p[index + 1] == id
                        {
                            bytes.extend_from_slice(checked[index]);
                            return Ok(Some(id));
                        }
                        select(
                            projector.as_ref(),
                            self.grammar,
                            &mut semantics,
                            &mut bytes,
                            &mut rejected,
                            id,
                            row,
                            scores,
                        )
                    },
                )? {
                    stopped = true;
                }
            }
        }
        ensure!(
            stats.tokens.len() < limit,
            "no complete output before limit"
        );
        self.grammar.finish_projection(&semantics)?;
        (self.semantic_batches, self.semantic_checks) = semantics.counters();
        Ok((
            ConstrainedOutput {
                ids: stats.tokens.clone(),
                source: String::from_utf8(bytes)?,
                rejected,
            },
            stats,
        ))
    }
}
