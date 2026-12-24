//! Semantic programs on finite token DAGs. Specialization executes the programs
//! once per (node, environment) and leaves ordinary token edges for replay.
use super::{NorthSchema, State, tokens};
use anyhow::{Context, Result, ensure};
use burn::tensor::Device;
use std::collections::{HashMap, VecDeque};

mod machine;
pub(super) use machine::Env;
use machine::Shape;
pub use machine::{Catalog, Lookup, Op, Providers, Symbol, SymbolProvider, Type};

#[derive(Clone, Debug)]
pub struct Edge {
    pub token: u32,
    pub next: usize,
    pub program: Vec<Op>,
}

impl Edge {
    pub fn new(token: u32, next: usize, program: impl Into<Vec<Op>>) -> Self {
        Self {
            token,
            next,
            program: program.into(),
        }
    }
}

/// Root is node zero. Leaves must have balanced stacks on every path.
pub struct SemanticDag {
    nodes: Vec<Vec<Edge>>,
}

/// Bound the number of environments and edge trials separately. Exceeding
/// either budget fails the whole build instead of silently removing choices.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub states: usize,
    pub trials: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            states: 65536,
            trials: 1_000_000,
        }
    }
}

type Edges = Vec<(u32, usize)>;

/// Complete legal paths for a single immutable provider snapshot.
pub struct BoundDag {
    nodes: Vec<Edges>,
    pub states_examined: usize,
    pub edges_examined: usize,
}

impl SemanticDag {
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    pub fn new(mut nodes: Vec<Vec<Edge>>) -> Result<Self> {
        let n = nodes.len();
        ensure!(n > 0 && !nodes[0].is_empty(), "missing root edges");
        let mut incoming = vec![0usize; n];
        for edges in &mut nodes {
            edges.sort_by_key(|e| e.token);
            ensure!(
                edges.windows(2).all(|w| w[0].token != w[1].token),
                "duplicate token"
            );
            for edge in edges {
                ensure!(
                    edge.next < n && edge.token <= i32::MAX as u32,
                    "invalid semantic edge"
                );
                incoming[edge.next] += 1;
            }
        }
        ensure!(incoming[0] == 0, "cycle at root");
        let mut shapes = vec![None; n];
        shapes[0] = Some(Shape::default());
        let mut pending = vec![0];
        let mut visited = 0;
        while let Some(i) = pending.pop() {
            visited += 1;
            let shape = shapes[i].unwrap();
            if nodes[i].is_empty() {
                ensure!(shape == Shape::default(), "unbalanced stacks at leaf {i}");
            }
            for edge in &nodes[i] {
                let mut next = shape;
                for op in &edge.program {
                    next.apply(op)
                        .with_context(|| format!("node {i}, token {}", edge.token))?;
                }
                ensure!(
                    *shapes[edge.next].get_or_insert(next) == next,
                    "incompatible stack depths at join {}",
                    edge.next
                );
                incoming[edge.next] -= 1;
                if incoming[edge.next] == 0 {
                    pending.push(edge.next);
                }
            }
        }
        ensure!(visited == n, "cycle or unreachable semantic node");
        Ok(Self { nodes })
    }

    /// Evaluate against one stable provider. Rebind after edits to the index.
    pub fn bind(&self, provider: &dyn SymbolProvider, budget: Budget) -> Result<BoundDag> {
        ensure!(budget.states > 0, "empty state budget");
        let start = (0, Env::default());
        let mut index = HashMap::from([(start.clone(), 0)]);
        let mut pending = VecDeque::from([start]);
        let mut nodes = Vec::new();
        let mut leaves = Vec::new();
        let mut trials = 0;
        let mut symbols = HashMap::new();
        while let Some((node, env)) = pending.pop_front() {
            let mut edges = Vec::new();
            leaves.push(self.nodes[node].is_empty());
            for edge in &self.nodes[node] {
                ensure!(trials < budget.trials, "semantic edge budget exhausted");
                trials += 1;
                let mut child = env.clone();
                if !edge.program.iter().all(|op| {
                    child.apply(op, provider.coercions(), &mut |key| {
                        symbols
                            .entry(key.clone())
                            .or_insert_with(|| provider.lookup(key))
                            .clone()
                    })
                }) {
                    continue;
                }
                let key = (edge.next, child);
                let next = index.len();
                let destination = match index.entry(key) {
                    std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        ensure!(next < budget.states, "semantic state budget exhausted");
                        pending.push_back(e.key().clone());
                        *e.insert(next)
                    }
                };
                edges.push((edge.token, destination));
            }
            nodes.push(edges);
        }
        let states_examined = nodes.len();
        let nodes = compact(nodes, leaves)?;
        Ok(BoundDag {
            nodes,
            states_examined,
            edges_examined: trials,
        })
    }
}

// Work backwards from actual accepting leaves. A nonterminal with no valid
// successors is a dead end. Merge equivalent suffixes after all effects run.
fn compact(mut nodes: Vec<Edges>, leaves: Vec<bool>) -> Result<Vec<Edges>> {
    let mut parents = vec![Vec::new(); nodes.len()];
    let mut remaining = Vec::with_capacity(nodes.len());
    let mut ready = Vec::new();
    for (i, edges) in nodes.iter().enumerate() {
        for &(_, j) in edges {
            parents[j].push(i);
        }
        remaining.push(edges.len());
        if edges.is_empty() {
            ready.push(i);
        }
    }
    let mut remap = vec![None; nodes.len()];
    let mut unique = HashMap::new();
    while let Some(i) = ready.pop() {
        nodes[i].retain_mut(|(_, j)| {
            if let Some(next) = remap[*j] {
                *j = next;
                true
            } else {
                false
            }
        });
        if leaves[i] || !nodes[i].is_empty() {
            let id = unique.len();
            remap[i] = Some(*unique.entry(std::mem::take(&mut nodes[i])).or_insert(id));
        }
        for &parent in &parents[i] {
            remaining[parent] -= 1;
            if remaining[parent] == 0 {
                ready.push(parent);
            }
        }
    }
    let root = remap[0].context("no legal semantic completion")?;
    // All live states were reached from the root, which is processed last.
    let mut result = vec![Vec::new(); unique.len()];
    for (mut edges, i) in unique {
        for (_, j) in &mut edges {
            *j = root - *j;
        }
        result[root - i] = edges;
    }
    Ok(result)
}

impl BoundDag {
    pub fn nodes(&self) -> &[Edges] {
        &self.nodes
    }

    #[cfg(feature = "cuda")]
    pub fn to_syntax_dag(&self, device: &Device) -> Result<super::SyntaxDag> {
        super::SyntaxDag::new(self.nodes.clone(), device)
    }

    /// Use the same filtered token sets for eager or sampled generation.
    pub fn to_schema(&self, device: &Device) -> Result<NorthSchema> {
        let mut states = Vec::with_capacity(self.nodes.len());
        let mut vocab = 0;
        for edges in &self.nodes {
            let (ids, next): (Vec<_>, Vec<_>) = edges.iter().copied().unzip();
            if let Some(&last) = ids.last() {
                vocab = vocab.max(last as usize + 1);
            }
            let rows = if ids.len() > 1 {
                Some(tokens(&ids, device)?)
            } else {
                None
            };
            states.push(State { ids, next, rows });
        }
        Ok(NorthSchema {
            states,
            device: device.clone(),
            vocab,
        })
    }
}

#[cfg(test)]
mod tests;

/// Build a sequence of tokenized fragments. Alternatives can share a prefix
/// and converge at the same successor. Programs run on the final token.
/// Include a delimiter in alternatives when one spelling prefixes another.
pub struct Builder {
    nodes: Vec<Vec<Edge>>,
    tail: usize,
}

impl Default for Builder {
    fn default() -> Self {
        Self {
            nodes: vec![vec![]],
            tail: 0,
        }
    }
}

impl Builder {
    pub fn fragment(&mut self, tokens: &[u32], program: impl Into<Vec<Op>>) -> Result<()> {
        self.choice([(tokens.to_vec(), program.into())])
    }

    pub fn choice(
        &mut self,
        alternatives: impl IntoIterator<Item = (Vec<u32>, Vec<Op>)>,
    ) -> Result<()> {
        let start = self.nodes.len();
        let mut trie = vec![std::collections::BTreeMap::<u32, (usize, Vec<Op>)>::new()];
        for (tokens, program) in alternatives {
            let (&last, prefix) = tokens.split_last().context("empty token sequence")?;
            let mut i = 0;
            for &token in prefix {
                let next = trie.len();
                let (child, _) = trie[i].entry(token).or_insert((next, vec![]));
                ensure!(*child != 0, "ambiguous token prefix");
                i = *child;
                if i == next {
                    trie.push(Default::default());
                }
            }
            ensure!(
                trie[i].insert(last, (0, program)).is_none(),
                "duplicate or ambiguous token sequence"
            );
        }
        ensure!(!trie[0].is_empty(), "empty choice");
        let end = start + trie.len() - 1;
        for (i, branches) in trie.into_iter().enumerate() {
            let edges = branches
                .into_iter()
                .map(|(id, (child, ops))| {
                    Edge::new(id, if child == 0 { end } else { start + child - 1 }, ops)
                })
                .collect();
            if i == 0 {
                self.nodes[self.tail] = edges;
            } else {
                self.nodes.push(edges);
            }
        }
        self.nodes.push(vec![]);
        self.tail = end;
        Ok(())
    }

    /// Enumerate a closed slot, including every possible local spelling.
    /// Resolve each complete name against its path and check the active
    /// expectation. Rebuild the slot if the provider's name set changes.
    pub fn reference(
        &mut self,
        provider: &dyn SymbolProvider,
        namespace: &str,
        locals: &[&str],
        mut encode: impl FnMut(&str) -> Result<Vec<u32>>,
    ) -> Result<()> {
        let mut names = provider
            .names(namespace)
            .context("reference requires an exhaustive name set")?;
        names.extend(locals.iter().map(|s| s.to_string()));
        names.sort();
        names.dedup();
        let mut alternatives = Vec::with_capacity(names.len());
        for name in names {
            alternatives.push((
                encode(&name)?,
                vec![Op::Resolve(Symbol::new(namespace, name)), Op::Check],
            ));
        }
        self.choice(alternatives)
    }

    pub fn build(self) -> Result<SemanticDag> {
        SemanticDag::new(self.nodes)
    }
}

#[cfg(feature = "cuda")]
mod device;
#[cfg(feature = "cuda")]
pub use device::DeviceStack;

/// Transactional CPU interpreter for incremental constraints.
#[derive(Default, Clone)]
pub struct HostStack {
    shape: Shape,
    env: Env,
}
impl HostStack {
    pub fn apply(&mut self, ops: &[Op], provider: &dyn SymbolProvider) -> Result<bool> {
        let mut trial = self.clone();
        for op in ops {
            trial.shape.apply(op)?;
        }
        if !ops.iter().all(|op| {
            trial
                .env
                .apply(op, provider.coercions(), &mut |k| provider.lookup(k))
        }) {
            return Ok(false);
        }
        *self = trial;
        Ok(true)
    }
}
