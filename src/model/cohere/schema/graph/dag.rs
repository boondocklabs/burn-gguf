//! Finite greedy syntax with device-side traversal.
use super::*;
mod kernel;

/// Adjacency lists use (token ID, successor index). Node zero is the root
/// and empty lists are accepting leaves. Shared successors are allowed.
pub struct SyntaxDag {
    table: Tensor<2, Int>,
    width: usize,
    shortest: usize,
    depth: usize,
    vocab: usize,
}

struct Plan {
    data: Vec<i32>,
    width: usize,
    shortest: usize,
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
    let mut visited = 0;
    while let Some(i) = pending.pop() {
        visited += 1;
        for &(_, j) in &nodes[i] {
            shortest[j] = shortest[j].min(shortest[i] + 1);
            distance[j] = distance[j].max(distance[i] + 1);
            incoming[j] -= 1;
            if incoming[j] == 0 {
                pending.push(j);
            }
        }
    }
    ensure!(visited == n, "cyclic or unreachable syntax nodes");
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

/// One captured projection and transition graph for all nodes.
pub struct DagSession<'a> {
    graph: BackendGraph<Dispatch>,
    buffers: kernel::Buffers,
    base: NorthSchemaSession<'a, SyntaxDag>,
}

impl<'a> DagSession<'a> {
    pub fn new(model: &'a NorthMiniCode, dag: &'a SyntaxDag, capacity: usize) -> Result<Self> {
        let device = dag.table.device();
        ensure!(
            dag.vocab <= model.vocab && model.final_norm.gamma.val().device() == device,
            "model and DAG mismatch"
        );
        let base = NorthSchemaSession::init(model, dag, &device, capacity)?;
        let history = Tensor::<2, Int>::zeros(
            [1, 1 + 2 * capacity.min(dag.depth)],
            (&device, burn::tensor::DType::I32),
        );
        let run = || {
            let ids = kernel::rows(dag.table.clone(), history.clone(), dag.width);
            let head = model.lm_head.weight.as_ref().unwrap();
            let scores =
                head.vocabulary_rows(base.transformer.output.clone(), ids) * model.logit_scale;
            let winner = scores.argmax(1).cast(IntDType::I32);
            kernel::commit(
                dag.table.clone(),
                winner,
                (history.clone(), base.token.clone(), base.position.clone()),
            )
        };
        for _ in 0..2 {
            let _ = run().0.try_to_data()?;
        }
        let (graph, buffers) = capture_step(&device, run)?;
        Ok(Self {
            graph,
            buffers,
            base,
        })
    }

    /// Replay up to the longest path. A leaf freezes the device cursor.
    /// No per-token host reads, sampling penalties or CPU syntax traversal.
    pub fn generate(&mut self, prompt: &[u32], limit: usize) -> Result<Vec<u32>> {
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
        base.advance(prompt, prompt.len(), &mut 0)?;
        let device = base.device.as_dispatch();
        // A leaf is impossible before the shortest path. Thereafter poll
        // in small batches so a short BPE path does not pay for byte fallback.
        let mut done = 0;
        let mut until = steps.min(base.schema.shortest);
        loop {
            // Safety: both graphs share stable token, position and hidden buffers.
            // Each transition advances at most once, bounded by available KV space.
            unsafe {
                for i in done..until {
                    if i > 0 {
                        Dispatch::graph_replay(device, &base.transformer.graph)?;
                    }
                    Dispatch::graph_replay(device, &self.graph)?;
                }
            }
            let values = self.buffers.0.clone().try_to_data()?.try_to_vec::<i32>()?;
            let n = values[0] as usize;
            ensure!(n > 0 && n <= until, "invalid DAG cursor");
            if values[2 * n] == -1 {
                return Ok((0..n).map(|i| values[1 + 2 * i] as u32).collect());
            }
            ensure!(until < steps, "incomplete DAG");
            done = until;
            until = (until + 4).min(steps);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn topology() -> Result<()> {
        let p = pack(vec![vec![(7, 2), (3, 1)], vec![(5, 2)], vec![]])?;
        assert_eq!(p.shortest, 1);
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
