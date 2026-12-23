//! Finite greedy syntax with device-side traversal.
use super::*;
mod kernel;

/// Adjacency lists use (token ID, successor index). Node zero is the root
/// and empty lists are accepting leaves. Shared successors are allowed.
pub struct SyntaxDag {
    table: Tensor<2, Int>,
    width: usize,
    shortest: usize,
    spans: Vec<Span>,
    depth: usize,
    vocab: usize,
}

// Number of consecutive singleton edges or minimum distance to the
// next singleton/leaf across all possible choices. No speculative KV writes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Span {
    Forced(usize),
    Choices(usize),
    End,
}

struct Plan {
    data: Vec<i32>,
    width: usize,
    shortest: usize,
    spans: Vec<Span>,
    depth: usize,
    vocab: usize,
}

fn pack(mut nodes: Vec<Vec<(u32, usize)>>) -> Result<Plan> {
    let n = nodes.len();
    ensure!(n > 0 && !nodes[0].is_empty(), "missing DAG root edges");
    let mut incoming = vec![0usize; n];
    let mut width = 0;
    let mut vocab = 0;
    for edges in &mut nodes {
        edges.sort_unstable();
        ensure!(
            edges.windows(2).all(|e| e[0].0 != e[1].0),
            "duplicate token"
        );
        width = width.max(edges.len());
        for &(id, next) in edges.iter() {
            ensure!(next < n && id <= i32::MAX as u32, "invalid DAG edge");
            incoming[next] += 1;
            vocab = vocab.max(id as usize + 1);
        }
    }
    ensure!(incoming[0] == 0, "cycle at root");
    let mut distance = vec![0; n];
    let mut shortest = vec![usize::MAX; n];
    shortest[0] = 0;
    let mut pending = vec![0];
    let mut order = Vec::with_capacity(n);
    while let Some(i) = pending.pop() {
        order.push(i);
        for &(_, j) in &nodes[i] {
            shortest[j] = shortest[j].min(shortest[i] + 1);
            distance[j] = distance[j].max(distance[i] + 1);
            incoming[j] -= 1;
            if incoming[j] == 0 {
                pending.push(j);
            }
        }
    }
    ensure!(order.len() == n, "cyclic or unreachable syntax nodes");
    let mut spans = vec![Span::End; n];
    for i in order.into_iter().rev() {
        spans[i] = match nodes[i].as_slice() {
            [] => Span::End,
            [(_, j)] => Span::Forced(
                1 + match spans[*j] {
                    Span::Forced(k) => k,
                    _ => 0,
                },
            ),
            edges => Span::Choices(
                1 + edges
                    .iter()
                    .map(|&(_, j)| match spans[j] {
                        Span::Choices(k) => k,
                        _ => 0,
                    })
                    .min()
                    .unwrap(),
            ),
        };
    }
    let mut data = vec![0; n + 1];
    for (i, edges) in nodes.iter().enumerate() {
        data[i] = i32::try_from(data.len())?;
        for &(id, j) in edges {
            data.push(id as i32);
            data.push(if nodes[j].is_empty() {
                -1
            } else {
                i32::try_from(j)?
            });
        }
        data[i + 1] = i32::try_from(data.len())?;
    }
    Ok(Plan {
        data,
        width,
        spans,
        shortest: nodes
            .iter()
            .zip(shortest)
            .filter_map(|(edges, d)| edges.is_empty().then_some(d))
            .min()
            .unwrap(),
        depth: *distance.iter().max().unwrap(),
        vocab,
    })
}

impl SyntaxDag {
    pub fn new(nodes: Vec<Vec<(u32, usize)>>, device: &Device) -> Result<Self> {
        let Plan {
            data,
            width,
            spans,
            shortest,
            depth,
            vocab,
        } = pack(nodes)?;
        let len = data.len();
        let table =
            Tensor::<2, Int>::from_data(burn::tensor::TensorData::new(data, [1, len]), device)
                .cast(IntDType::I32);
        Ok(Self {
            table,
            width,
            spans,
            shortest,
            depth,
            vocab,
        })
    }

    /// Convert a finite Facet grammar. Unbounded loops require a parser
    /// or a caller-supplied unrolling bound.
    pub fn from_schema(schema: &NorthSchema) -> Result<Self> {
        Self::new(
            schema
                .states
                .iter()
                .map(|s| s.ids.iter().copied().zip(s.next.iter().copied()).collect())
                .collect(),
            &schema.device,
        )
    }

    pub fn min_tokens(&self) -> usize {
        self.shortest
    }
    pub fn max_tokens(&self) -> usize {
        self.depth
    }
    pub fn max_choices(&self) -> usize {
        self.width
    }
}

/// Greedy replay with a combined transformer and syntax graph.
pub struct DagSession<'a> {
    graph: BackendGraph<Dispatch>,
    buffers: kernel::Buffers,
    forced: BackendGraph<Dispatch>,
    _forced_buffers: kernel::Buffers,
    _force_slot: Tensor<2, Int>,
    base: NorthSchemaSession<'a, SyntaxDag>,
    split: bool,
}

impl<'a> DagSession<'a> {
    pub fn new(model: &'a NorthMiniCode, dag: &'a SyntaxDag, capacity: usize) -> Result<Self> {
        Self::build(model, dag, capacity, false)
    }

    pub(in crate::model::cohere::schema) fn build(
        model: &'a NorthMiniCode,
        dag: &'a SyntaxDag,
        capacity: usize,
        split: bool,
    ) -> Result<Self> {
        let device = dag.table.device();
        ensure!(
            dag.vocab <= model.vocab && model.final_norm.gamma.val().device() == device,
            "model and DAG mismatch"
        );
        let base = NorthSchemaSession::init(model, dag, &device, capacity)?;
        // Freeze the cursor at a leaf during graph planning. Warmup runs must
        // never advance a short cache beyond its last valid position.
        let mut init = vec![0i32; 1 + 2 * capacity.min(dag.depth)];
        init[0] = 1;
        init[2] = -1;
        let len = init.len();
        let history =
            Tensor::<2, Int>::from_data(burn::tensor::TensorData::new(init, [1, len]), &device)
                .cast(IntDType::I32);
        let mut decode = base.cache.clone();
        for layer in decode.layers.iter_mut().flatten() {
            layer.graph_prefill = false;
        }
        let commit = |winner| {
            kernel::commit(
                dag.table.clone(),
                winner,
                (history.clone(), base.token.clone(), base.position.clone()),
            )
        };
        let run = || {
            let hidden = if split {
                base.transformer.output.clone()
            } else {
                let x = model.prefill_hidden(base.token.clone(), &device, &mut decode.clone());
                let h = x.dims()[2];
                prefill::input_norm(x, &model.final_norm).reshape([1, h])
            };
            let ids = kernel::rows(dag.table.clone(), history.clone(), dag.width);
            let head = model.lm_head.weight.as_ref().unwrap();
            let scores = head.vocabulary_rows(hidden, ids) * model.logit_scale;
            commit(scores.argmax(1).cast(IntDType::I32))
        };
        for _ in 0..2 {
            let _ = run().0.try_to_data()?;
        }
        let (graph, buffers) = capture_step(&device, run)?;
        let force_slot = Tensor::<2, Int>::from_data([[-1i32]], &device).cast(IntDType::I32);
        let force = || commit(force_slot.clone());
        let _ = force().0.try_to_data()?;
        let (forced, forced_buffers) = capture_step(&device, force)?;
        Ok(Self {
            graph,
            buffers,
            forced,
            _forced_buffers: forced_buffers,
            _force_slot: force_slot,
            base,
            split,
        })
    }

    /// Batch initial forced tokens with the prompt. After a model choice,
    /// replay short runs without a projection and prefill longer spans when
    /// tensor cores are enabled. A terminal suffix needs no further KV writes.
    pub fn generate(&mut self, prompt: &[u32], limit: usize) -> Result<Vec<u32>> {
        self.decode(prompt, limit, true, 4)
    }

    pub(in crate::model::cohere::schema) fn decode(
        &mut self,
        prompt: &[u32],
        limit: usize,
        skip: bool,
        threshold: usize,
    ) -> Result<Vec<u32>> {
        let base = &mut self.base;
        ensure!(
            !prompt.is_empty()
                && prompt.len() < base.capacity
                && prompt.iter().all(|&id| (id as usize) < base.model.vocab),
            "invalid prompt"
        );
        let steps = limit
            .min(base.capacity - prompt.len())
            .min(base.schema.depth);
        ensure!(steps > 0, "incomplete DAG");
        (self.buffers.0, base.position) =
            refresh_inputs(self.buffers.0.clone(), base.position.clone(), 0, 0);
        let mut node = 0;
        let mut done = 0;
        loop {
            let (forced, count) = if skip {
                match base.schema.spans[node] {
                    Span::Forced(n) => (true, n),
                    Span::Choices(n) => (false, n),
                    Span::End => bail!("unexpected leaf"),
                }
            } else {
                (false, if done == 0 { base.schema.shortest } else { 4 })
            };
            ensure!(!forced || count <= steps - done, "incomplete DAG");
            let count = count.min(steps - done);
            let launches = if forced { 1 } else { count };
            if !forced && done == 0 {
                Self::prepare(base, prompt, 0, true)?;
            }
            // Safety: all graphs share private stable token, position, history
            // and KV buffers. Steps are bounded by the remaining cache space.
            unsafe {
                for _ in 0..launches {
                    if self.split && !forced {
                        Dispatch::graph_replay(base.device.as_dispatch(), &base.transformer.graph)?;
                    }
                    Dispatch::graph_replay(
                        base.device.as_dispatch(),
                        if forced { &self.forced } else { &self.graph },
                    )?;
                }
            }
            let values = self.buffers.0.clone().try_to_data()?.try_to_vec::<i32>()?;
            let n = values[0] as usize;
            ensure!(n > done && n <= done + count, "invalid DAG cursor");
            if values[2 * n] == -1 {
                return Ok((0..n).map(|i| values[1 + 2 * i] as u32).collect());
            }
            ensure!(n < steps, "incomplete DAG");
            node = values[2 * n] as usize;
            if forced {
                // The previous sampled token still needs its KV write. Leave
                // the last forced token as input to the next combined replay.
                let mut pending = if done == 0 {
                    prompt.to_vec()
                } else {
                    vec![values[2 * done - 1] as u32]
                };
                pending.extend((done..n).map(|i| values[1 + 2 * i] as u32));
                let offset = if done == 0 {
                    0
                } else {
                    prompt.len() + done - 1
                };
                Self::prepare(base, &pending, offset, done == 0 || count >= threshold)?;
            }
            done = n;
        }
    }

    fn prepare(
        base: &mut NorthSchemaSession<'_, SyntaxDag>,
        pending: &[u32],
        mut cursor: usize,
        batch: bool,
    ) -> Result<()> {
        let (&last, prefix) = pending.split_last().context("missing replay input")?;
        if batch && prefix.len() > 1 && base.prefill_chunk > 1 {
            base.prefill_at(prefix, &mut cursor)?;
        } else {
            base.advance(prefix, 0, &mut cursor)?;
        }
        (base.token, base.position) =
            refresh_inputs(base.token.clone(), base.position.clone(), last, cursor);
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn runs_stop_at_the_first_possible_change() -> Result<()> {
        let p = pack(vec![
            vec![(1, 1), (2, 2)],
            vec![(1, 2), (2, 3)],
            vec![(1, 3), (2, 4)],
            vec![(7, 4)],
            vec![(9, 5)],
            vec![],
        ])?;
        assert_eq!(
            p.spans,
            [
                Span::Choices(2),
                Span::Choices(1),
                Span::Choices(1),
                Span::Forced(2),
                Span::Forced(1),
                Span::End
            ]
        );
        Ok(())
    }

    #[test]
    fn topology() -> Result<()> {
        let p = pack(vec![vec![(7, 2), (3, 1)], vec![(5, 2)], vec![]])?;
        assert_eq!(p.shortest, 1);
        assert_eq!(p.spans, [Span::Choices(1), Span::Forced(1), Span::End]);
        assert_eq!((p.width, p.depth, p.vocab), (2, 2, 8));
        assert_eq!(p.data, [4, 8, 10, 10, 3, 1, 7, -1, 5, -1]);
        for nodes in [
            vec![vec![(1, 1)]],
            vec![vec![(1, 0)]],
            vec![vec![(1, 1), (1, 1)], vec![]],
            vec![vec![(1, 1)], vec![], vec![]],
        ] {
            assert!(pack(nodes).is_err());
        }
        Ok(())
    }
}
