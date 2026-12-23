use super::super::constraint::*;
use super::*;
impl ReferencePlan<'_> {
    // Flatten ragged (position, token) pairs into a single routed matvec.
    // Each pair reads one hidden vector and exactly one vocabulary row.
    pub(in crate::model::cohere) fn project(
        &self,
        model: &NorthMiniCode,
        hidden: Tensor<2>,
        start: usize,
        count: usize,
        stats: &mut ProjectionStats,
    ) -> Result<(Vec<u32>, Vec<Option<usize>>, Option<Tensor<3>>)> {
        let device = hidden.device();
        let [width, h] = hidden.dims();
        let mut winners = vec![0; width];
        let mut dense = vec![];
        let mut map = vec![None; width];
        let mut positions = vec![];
        let mut ids = vec![];
        let mut spans = vec![];
        for (i, choice) in self.0[start..start + count].iter().enumerate() {
            if let Some(r) = choice {
                ensure!(
                    (*r.legal.last().unwrap() as usize) < model.vocab,
                    "token outside vocabulary"
                );
                let begin = ids.len();
                ids.extend_from_slice(&r.legal);
                positions.extend(std::iter::repeat_n(i as u32, r.legal.len()));
                spans.push((i, begin..ids.len()));
                stats.excluded += r.all.len() - r.legal.len();
            } else {
                map[i] = Some(dense.len());
                dense.push(i as u32);
            }
        }
        stats.multi += usize::from(spans.len() > 1);
        stats.mixed += usize::from(!dense.is_empty());
        stats.positions += spans.len();
        let head = model
            .lm_head
            .weight
            .as_ref()
            .context("missing target head")?;
        let scores = if dense.is_empty() {
            None
        } else {
            let x = hidden
                .clone()
                .select(0, tokens(&dense, &device)?.reshape([dense.len()]));
            Some((head.matmul(x, 0) * model.logit_scale).reshape([1, dense.len(), model.vocab]))
        };
        let picks = scores.as_ref().map(|x| x.clone().argmax(2));
        // The benchmark keeps the same open rows and speculative schedule.
        // Only the typed head changes between dense and indexed scoring.
        let full = self.0[start..start + count]
            .iter()
            .flatten()
            .any(|r| r.full);
        let logits = if full {
            stats.rows += spans.len() * model.vocab;
            let mut indices = Vec::with_capacity(ids.len());
            let mut typed = Vec::with_capacity(spans.len());
            for (row, (i, span)) in spans.iter().enumerate() {
                typed.push(*i as u32);
                indices.extend(
                    ids[span.clone()]
                        .iter()
                        .map(|id| (row * model.vocab) as u32 + id),
                );
            }
            let x = hidden.select(0, tokens(&typed, &device)?.reshape([typed.len()]));
            head.matmul(x, 0)
                .reshape([typed.len() * model.vocab])
                .select(0, tokens(&indices, &device)?.reshape([ids.len()]))
                .reshape([1, ids.len()])
        } else {
            stats.rows += ids.len();
            let rows = tokens(&ids, &device)?;
            if spans.len() == 1 {
                let i = spans[0].0;
                head.vocabulary_rows(hidden.slice([i..i + 1, 0..h]), rows)
            } else {
                let x = hidden.select(0, tokens(&positions, &device)?.reshape([ids.len()]));
                head.vocabulary_rows(x, rows.reshape([ids.len(), 1]))
            }
        };
        let values = (logits * model.logit_scale)
            .try_to_data()?
            .try_to_vec::<f32>()?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "invalid reference logit"
        );
        for (i, span) in spans {
            let mut best = span.start;
            for j in span {
                if values[j] > values[best] {
                    best = j;
                }
            }
            winners[i] = ids[best];
        }
        if let Some(picks) = picks {
            let picks = picks.try_to_data()?.convert::<i32>().try_to_vec::<i32>()?;
            for (i, id) in dense.into_iter().zip(picks) {
                winners[i as usize] = id as u32;
            }
        }
        Ok((winners, map, scores))
    }
}

impl Choices {
    pub fn project(
        &self,
        model: &NorthMiniCode,
        hidden: Tensor<2>,
        stats: &mut ProjectionStats,
    ) -> Result<u32> {
        let head = model
            .lm_head
            .weight
            .as_ref()
            .context("expected loaded output head")?;
        let ids = if self.full { &self.all } else { &self.legal };
        ensure!(
            (ids[ids.len() - 1] as usize) < model.vocab,
            "token outside vocabulary"
        );
        let rows = tokens(ids, &hidden.device())?;
        let scores = if self.full {
            head.matmul(hidden, 0).select(1, rows.flatten(0, 1))
        } else {
            head.vocabulary_rows(hidden, rows)
        };
        let scores = (scores * model.logit_scale)
            .try_to_data()?
            .try_to_vec::<f32>()?;
        let mut best = None;
        let mut raw = None;
        for (&id, score) in ids.iter().zip(scores) {
            ensure!(score.is_finite(), "invalid reference logit");
            if raw.is_none_or(|(_, s)| score > s) {
                raw = Some((id, score));
            }
            if (!self.full || self.legal.binary_search(&id).is_ok())
                && best.is_none_or(|(_, s)| score > s)
            {
                best = Some((id, score));
            }
        }
        let winner = best.context("no legal reference")?.0;
        stats.positions += 1;
        stats.rows += if self.full { model.vocab } else { ids.len() };
        stats.excluded += self.all.len() - self.legal.len();
        let raw = raw.unwrap().0;
        if raw != winner {
            if let Some(entry) = stats.wrong.get_mut(stats.rejected_winners) {
                *entry = Some((raw, self.module));
            }
            stats.rejected_winners += 1;
        }
        Ok(winner)
    }
}

impl<'a, C: TokenConstraint> NorthSchemaSession<'a, C> {
    pub fn for_constraint(
        model: &'a NorthMiniCode,
        grammar: &'a C,
        capacity: usize,
    ) -> Result<Self> {
        let device = model.final_norm.gamma.val().device();
        ensure!(
            grammar
                .stops()
                .iter()
                .all(|&id| (id as usize) < model.vocab),
            "invalid stop token"
        );
        Self::init(model, grammar, &device, capacity)
    }

    /// Greedy decoding. Rank candidates lazily against the grammar. The
    /// adapter determines when output is complete.
    pub fn generate_constrained(
        &mut self,
        prompt: &[u32],
        limit: usize,
    ) -> Result<ConstrainedOutput> {
        ensure!(
            !prompt.is_empty()
                && prompt.len() < self.capacity
                && prompt.iter().all(|&id| (id as usize) < self.model.vocab),
            "invalid prompt"
        );
        let mut semantics = self.schema.cursor(&self.device)?;
        let mut cursor = 0;
        let mut ids = Vec::new();
        let mut bytes = Vec::new();
        let mut rejected = 0;
        let device = self.device.clone();
        for _ in 0..limit.min(self.capacity - prompt.len()) {
            let pending = if let Some(last) = ids.last() {
                std::slice::from_ref(last)
            } else {
                prompt
            };
            self.advance(pending, prompt.len(), &mut cursor)?;
            if let Some(choices) = self.schema.choices(&bytes) {
                let id = choices.project(
                    self.model,
                    self.transformer.output.clone(),
                    &mut ProjectionStats::default(),
                )?;
                let selected = self.schema.select(
                    &mut semantics,
                    &mut bytes,
                    &mut rejected,
                    Some(id),
                    || bail!("invalid projected token"),
                )?;
                ensure!(selected == Some(id), "adapter changed a projected token");
                ids.push(id);
                continue;
            }
            let projection = match self.heads.entry(0) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let head = self.model.lm_head.weight.as_ref().unwrap();
                    e.insert(Replay::capture(&device, || {
                        head.matmul(self.transformer.output.clone(), 0) * self.model.logit_scale
                    })?)
                }
            };
            // Safety: the projection reads the session's stable hidden output
            // on the same stream, and scores are read back before reuse.
            unsafe {
                Dispatch::graph_replay(device.as_dispatch(), &projection.graph)?;
            }
            let scores = projection
                .output
                .clone()
                .try_to_data()?
                .try_to_vec::<f32>()?;
            match self
                .schema
                .select(&mut semantics, &mut bytes, &mut rejected, None, || {
                    Ok(scores)
                })? {
                Some(id) => {
                    ensure!(
                        (id as usize) < self.model.vocab,
                        "adapter token outside vocabulary"
                    );
                    ids.push(id)
                }
                None => {
                    return Ok(ConstrainedOutput {
                        source: String::from_utf8(bytes)?,
                        ids,
                        rejected,
                    });
                }
            }
        }
        bail!(
            "no complete output before limit ({} tokens, {rejected} rejections): {}",
            ids.len(),
            String::from_utf8_lossy(&bytes)
                .chars()
                .rev()
                .take(200)
                .collect::<String>()
                .chars()
                .rev()
                .collect::<String>()
        )
    }
}
