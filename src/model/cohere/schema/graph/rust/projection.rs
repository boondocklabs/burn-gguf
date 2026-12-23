//! Closed, typed constant and function references embedded in otherwise open Rust.
use super::*;
use crate::model::cohere::schema::semantic::{Lookup, Symbol, SymbolProvider, Type as Ty};
use std::{borrow::Cow, collections::BTreeMap};

#[derive(Default, Debug, Clone, Copy)]
pub struct ProjectionStats {
    /// Typed positions scored, including discarded speculative rows.
    pub positions: usize,
    /// Verifier calls containing more than one typed position.
    pub multi: usize,
    /// Verifier calls combining open and typed positions.
    pub mixed: usize,
    /// Actual vocabulary rows scored at these positions.
    pub rows: usize,
    /// Rows legal for the spelling but excluded by type.
    pub excluded: usize,
    /// Measurable only in the full-projection control.
    pub rejected_winners: usize,
    #[cfg(test)]
    pub(super) wrong: [Option<(u32, usize)>; 8],
}

pub(super) struct References {
    pub(super) namespace: String,
    // Suffix after the module name, including any consumed colons.
    table: HashMap<Vec<u8>, HashMap<String, Choices>>,
    max: usize,
    locals: Option<UnaryLocals>,
}

struct UnaryLocals {
    inputs: HashMap<String, String>,
    vocab: HashMap<Vec<u8>, u32>,
}

#[derive(Clone)]
pub(in crate::model::cohere) struct Choices {
    all: Vec<u32>,
    legal: Vec<u32>,
    full: bool,
    #[cfg(test)]
    module: usize,
}

impl RustGrammar {
    /// Applies only at model token boundaries after the `crate` keyword
    /// or within the path. Unsupported types keep open Rust decoding.
    /// Restrict typed let/const/static initializers, direct function returns
    /// and final boolean operands to a constant from a complete "crate"
    /// namespace. The selected path must end in a semicolon.
    /// The surrounding source remains open. Rebuild if the snapshot changes.
    pub fn with_crate_constants(self, provider: &dyn SymbolProvider) -> Result<Self> {
        self.with_module_constants("crate", provider)
    }

    /// Register an explicit constant vocabulary. External modules activate
    /// after the full namespace and :: so a bare word is never forced.
    pub fn with_module_constants(
        self,
        namespace: &str,
        provider: &dyn SymbolProvider,
    ) -> Result<Self> {
        self.with_references(namespace, provider, false)
    }

    /// Restrict a direct call after a qualified path in a typed expression.
    /// Select by primitive return type through the opening parenthesis.
    /// Arguments remain open. Replaces any prior policy for this module.
    pub fn with_module_functions(
        self,
        namespace: &str,
        provider: &dyn SymbolProvider,
    ) -> Result<Self> {
        self.with_references(namespace, provider, true)
    }

    /// Opt into unary calls with a single in-scope primitive argument.
    /// Applies to simple typed let bindings inside straight-line functions.
    /// Unsupported scopes fall back to ordinary function name projection.
    pub fn with_local_calls(self, namespace: &str, provider: &dyn SymbolProvider) -> Result<Self> {
        let mut g = self.with_module_functions(namespace, provider)?;
        let mut inputs = HashMap::new();
        for name in provider.names(namespace).context("missing names")? {
            if let Lookup::Found(Ty::Function { params, .. }) =
                provider.lookup(&Symbol::new(namespace, &name))
                && let [Ty::Named(input)] = params.as_slice()
                && semantics::primitive(input) != Ty::Unknown
            {
                inputs.insert(name, input.clone());
            }
        }
        let vocab = g.bytes.iter().map(|(&id, b)| (b.clone(), id)).collect();
        g.references.last_mut().unwrap().locals = Some(UnaryLocals { inputs, vocab });
        Ok(g)
    }

    fn with_references(
        mut self,
        namespace: &str,
        provider: &dyn SymbolProvider,
        functions: bool,
    ) -> Result<Self> {
        ensure!(
            namespace.split("::").all(semantics::ident),
            "expected simple module path"
        );
        let names = provider
            .names(namespace)
            .context("expected exhaustive module vocabulary")?;
        ensure!(!names.is_empty(), "empty reference catalog");
        let vocab: HashMap<&[u8], u32> = self
            .bytes
            .iter()
            .map(|(&id, p)| (p.as_slice(), id))
            .collect();
        let mut prefixes: HashMap<Vec<u8>, BTreeMap<u32, HashSet<Ty>>> = HashMap::new();
        let mut types = HashSet::new();
        let mut max = 0;
        for name in names {
            ensure!(semantics::ident(&name), "expected simple ASCII item name");
            let ty = match provider.lookup(&Symbol::new(namespace, &name)) {
                Lookup::Found(t) => t,
                Lookup::Unknown => Ty::Unknown,
                Lookup::Missing => bail!("inconsistent reference snapshot"),
            };
            let (ty, delimiter) = match (functions, ty) {
                (true, Ty::Function { result, .. }) => {
                    ensure!(
                        matches!(result.as_ref(), Ty::Named(n) if semantics::primitive(n)!=Ty::Unknown),
                        "expected primitive return type"
                    );
                    (*result, '(')
                }
                (true, _) => bail!("expected function signature for {name}"),
                (false, ty) => (ty, ';'),
            };
            types.insert(ty.clone());
            let path = format!("::{name}{delimiter}");
            let path = path.as_bytes();
            max = max.max(path.len());
            // Byte fallback makes each surviving prefix completable. Include
            // merged tokens ending with the delimiter and common line endings.
            for i in 0..path.len() {
                ensure!(vocab.contains_key(&path[i..i + 1]), "missing byte fallback");
                let next = prefixes.entry(path[..i].to_vec()).or_default();
                for j in i + 1..=path.len() {
                    if let Some(&id) = vocab.get(&path[i..j]) {
                        next.entry(id).or_default().insert(ty.clone());
                    }
                }
                for ending in ["\n", "\n\n", " ", "\r\n"] {
                    let mut suffix = path[i..].to_vec();
                    suffix.extend_from_slice(ending.as_bytes());
                    if let Some(&id) = vocab.get(suffix.as_slice()) {
                        next.entry(id).or_default().insert(ty.clone());
                    }
                }
            }
        }
        // Unknown declarations remain eligible under every primitive
        // expectation, even if the catalog has no known match of that type.
        if types.contains(&Ty::Unknown) {
            for name in semantics::PRIMITIVES {
                types.insert(Ty::Named((*name).into()));
            }
        }
        let mut table = HashMap::new();
        for (prefix, edges) in prefixes {
            let mut by_type = HashMap::new();
            for target in &types {
                let Ty::Named(name) = target else { continue };
                if semantics::primitive(name) == Ty::Unknown {
                    continue;
                }
                let legal: Vec<_> = edges
                    .iter()
                    .filter_map(|(&id, ts)| {
                        (ts.contains(target) || ts.contains(&Ty::Unknown)).then_some(id)
                    })
                    .collect();
                if !legal.is_empty() {
                    by_type.insert(
                        name.clone(),
                        Choices {
                            legal,
                            all: edges.keys().copied().collect(),
                            full: false,
                            #[cfg(test)]
                            module: 0,
                        },
                    );
                }
            }
            table.insert(prefix, by_type);
        }
        self.references.retain(|r| r.namespace != namespace);
        self.references.push(References {
            namespace: namespace.into(),
            table,
            max,
            locals: None,
        });

        Ok(self)
    }

    pub(in crate::model::cohere) fn has_references(&self) -> bool {
        !self.references.is_empty()
    }

    pub(in crate::model::cohere) fn choices(&self, bytes: &[u8]) -> Option<Cow<'_, Choices>> {
        if let Some(c) = self.reference(bytes) {
            return Some(Cow::Borrowed(c));
        }
        if !self.references.iter().any(|r| r.locals.is_some()) {
            return None;
        }
        self.local_argument(bytes).map(Cow::Owned)
    }

    fn local_argument(&self, bytes: &[u8]) -> Option<Choices> {
        let open = bytes.iter().rposition(|&b| b == b'(')?;
        let arg = bytes[open + 1..].trim_ascii_start();
        if !arg
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b')'))
        {
            return None;
        }
        let before = std::str::from_utf8(&bytes[..open]).ok()?;
        let (path, name) = before.rsplit_once("::")?;
        let r = self
            .references
            .iter()
            .find(|r| path.ends_with(&r.namespace))?;
        let policy = r.locals.as_ref()?;
        let ty = policy.inputs.get(name)?;
        // Confirm a typed direct call, not text inside a comment or macro.
        let expected = self.reference(&bytes[..open])?;
        let paren = policy.vocab.get(b"(".as_slice())?;
        if expected.legal.binary_search(paren).is_err() {
            return None;
        }
        let lex = LexedStr::new(EDITION, before);
        let words: Vec<_> = (0..lex.len())
            .filter(|&i| !lex.kind(i).is_trivia())
            .map(|i| lex.text(i))
            .collect();
        let words = words.strip_prefix(&["pub"]).unwrap_or(&words);
        let ["fn", _, "(", rest @ ..] = words else {
            return None;
        };
        let end = rest.iter().position(|t| *t == ")")?;
        let mut bindings = BTreeMap::new();
        for param in rest[..end].split(|t| *t == ",").filter(|p| !p.is_empty()) {
            let [key, ":", t] = param else { return None };
            bindings.insert(*key, *t);
        }
        let body = &rest[rest.iter().position(|t| *t == "{")? + 1..];
        if body.iter().any(|t| matches!(*t, "{" | "}" | "!")) {
            return None;
        }
        let mut stmts = body.split(|t| *t == ";");
        let ["let", _, ":", _, "=", callee @ ..] = stmts.next_back()? else {
            return None;
        };
        if callee.join("") != format!("{}::{name}", r.namespace) {
            return None;
        }
        for stmt in stmts {
            let ["let", key, ":", t, "=", ..] = stmt else {
                return None;
            };
            bindings.insert(*key, *t);
        }
        let mut legal = vec![];
        for (key, t) in bindings {
            if t != ty || !semantics::ident(key) || key == "_" {
                continue;
            }
            let spelling = format!("{key});");
            let Some(tail) = spelling.as_bytes().strip_prefix(arg) else {
                continue;
            };
            for i in 1..=tail.len() {
                if let Some(&id) = policy.vocab.get(&tail[..i]) {
                    legal.push(id);
                }
            }
        }
        legal.sort_unstable();
        legal.dedup();
        if legal.is_empty() {
            return None;
        }
        Some(Choices {
            all: legal.clone(),
            legal,
            full: expected.full,
            #[cfg(test)]
            module: expected.module,
        })
    }

    fn reference(&self, bytes: &[u8]) -> Option<&Choices> {
        // Resolve the written module only after finding a possible suffix.
        // Keep the common non-reference path independent of source length.
        let max = self.references.iter().map(|r| r.max).max()?;
        let base = bytes.len().saturating_sub(max + 5);
        let tail = &bytes[base..];
        let end = if let Some(pos) = tail.windows(2).rposition(|p| p == b"::")
            && self
                .references
                .iter()
                .any(|r| r.table.contains_key(&tail[pos..]))
        {
            base + pos
        } else if bytes.ends_with(b"crate") {
            bytes.len()
        } else if bytes.ends_with(b"crate:") {
            bytes.len() - 1
        } else {
            return None;
        };
        let suffix = &bytes[end..];
        let text = std::str::from_utf8(&bytes[..end]).ok()?;
        let path_start = text
            .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == ':'))
            .map_or(0, |i| i + text[i..].chars().next().unwrap().len_utf8());
        let written = &text[path_start..];
        if written.is_empty() || (!suffix.starts_with(b"::") && written != "crate") {
            return None;
        }
        let mut imports = imports::Imports::default();
        // Only remove the path. The preceding tokens must still match a
        // complete expression introducer outside a macro or literal.
        let lex = LexedStr::new(EDITION, text);
        let mut words = vec![];
        let mut groups = 0usize;
        let mut macros = vec![];
        let mut returns = vec![];
        // A comment or string can contain the entire path. Require a
        // token boundary at the module, including after the return keyword.
        let path_token = (0..lex.len())
            .rev()
            .find(|&i| lex.text_start(i) == path_start)?;
        if lex.kind(path_token).is_trivia() {
            return None;
        }
        for i in 0..path_token {
            if lex.kind(i).is_trivia() {
                continue;
            }
            if imports::is_use(&words) && lex.kind(i) != SEMICOLON {
                words.push(lex.text(i));
                continue;
            }
            match lex.kind(i) {
                L_PAREN | L_BRACK => groups += 1,
                R_PAREN | R_BRACK => groups = groups.saturating_sub(1),
                L_CURLY => {
                    imports.enter();
                    // Use only the immediately enclosing function body.
                    // Never inherit its result into closures or nested blocks.
                    let header = words.strip_prefix(&["pub"]).unwrap_or(&words);
                    returns.push(match header {
                        ["fn", _, "(", .., ")", "-", ">", ty] => Some(*ty),
                        _ => None,
                    });
                    macros.push(
                        words.last() == Some(&"!") || words.starts_with(&["macro_rules", "!"]),
                    );
                    words.clear();
                    continue;
                }
                R_CURLY => {
                    imports.leave();
                    macros.pop();
                    returns.pop();
                    words.clear();
                    continue;
                }
                SEMICOLON => {
                    if groups == 0 && !macros.contains(&true) {
                        imports.record(&words);
                    }
                    words.clear();
                    continue;
                }
                _ => (),
            }
            words.push(lex.text(i));
        }
        if groups != 0 || macros.contains(&true) {
            return None;
        }
        let namespace = imports.resolve(written);
        let candidates = self
            .references
            .iter()
            .find(|r| r.namespace == namespace)?
            .table
            .get(suffix)?;
        let words = words.strip_prefix(&["pub"]).unwrap_or(&words);
        let (ty, rhs) = match words {
            ["let" | "const" | "static", _, ":", ty, "=", rhs @ ..]
            | ["let" | "static", "mut", _, ":", ty, "=", rhs @ ..] => (*ty, rhs),
            ["return", rhs @ ..] => ((*returns.last()?)?, rhs),
            _ => return None,
        };
        match rhs {
            [] => candidates.get(ty),
            // Keep this narrow: a leading && can also be a double borrow.
            [left, "&", "&"] | [left, "|", "|"] if ty == "bool" && semantics::ident(left) => {
                candidates.get("bool")
            }
            _ => None,
        }
    }

    // Include a final correction/bonus row. A draft outside a closed
    // subset cannot be accepted, so no later prefix is reachable.
    pub(in crate::model::cohere) fn plan(&self, bytes: &[u8], draft: &[u32]) -> ReferencePlan<'_> {
        let mut prefix = bytes.to_vec();
        let mut rows = Vec::with_capacity(draft.len() + 1);
        for &id in draft {
            let choices = self.choices(&prefix);
            let invalid = choices
                .as_ref()
                .is_some_and(|r| r.legal.binary_search(&id).is_err());
            rows.push(choices);
            if invalid {
                return ReferencePlan(rows);
            }
            let Some(piece) = self.bytes.get(&id) else {
                return ReferencePlan(rows);
            };
            prefix.extend_from_slice(piece);
        }
        rows.push(self.choices(&prefix));
        ReferencePlan(rows)
    }

    // Stop an adaptive packet at the anchor that enters a closed slot.
    // The next logit row must be projected from its typed candidate set.
    pub(in crate::model::cohere) fn before_reference(&self, bytes: &[u8], draft: &[u32]) -> usize {
        if self.references.is_empty() {
            return draft.len();
        }
        let mut prefix = bytes.to_vec();
        for (i, id) in draft.iter().enumerate() {
            let Some(piece) = self.bytes.get(id) else {
                break;
            };
            prefix.extend_from_slice(piece);
            if self.choices(&prefix).is_some() {
                return i;
            }
        }
        draft.len()
    }

    #[cfg(test)]
    pub(super) fn full_reference(&mut self) {
        for (module, r) in self.references.iter_mut().enumerate() {
            for row in r.table.values_mut().flat_map(|types| types.values_mut()) {
                row.full = true;
                row.module = module;
            }
        }
    }
}

pub(in crate::model::cohere) struct ReferencePlan<'a>(Vec<Option<Cow<'a, Choices>>>);

impl ReferencePlan<'_> {
    pub(in crate::model::cohere) fn proposals(&self) -> usize {
        self.0.len() - 1
    }

    pub(in crate::model::cohere) fn active(&self, start: usize, count: usize) -> bool {
        self.0[start..start + count].iter().any(Option::is_some)
    }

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
    pub(in crate::model::cohere) fn project(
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
            #[cfg(test)]
            if let Some(entry) = stats.wrong.get_mut(stats.rejected_winners) {
                *entry = Some((raw, self.module));
            }
            stats.rejected_winners += 1;
        }
        Ok(winner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::cohere::schema::semantic::Catalog;

    fn grammar() -> RustGrammar {
        let mut bytes: HashMap<u32, Vec<u8>> = (0..128).map(|i| (i, vec![i as u8])).collect();
        bytes.insert(128, b"FOO;\n".to_vec());
        bytes.insert(129, b"FOOBAR".to_vec());
        bytes.insert(130, b"crate".to_vec());
        RustGrammar {
            references: vec![],
            mode: RustSemantics::Cpu,
            provider: None,
            bytes,
            stops: HashSet::new(),
        }
    }

    #[test]
    fn calls_stop_constraining_at_arguments() -> Result<()> {
        let mut api = Catalog::closed();
        for (name, result) in [("get", "u16"), ("get_x", "u32"), ("got", "u16")] {
            api.insert(
                Symbol::new("hidden", name),
                Ty::Function {
                    params: vec![Ty::Named("u8".into())],
                    result: Box::new(Ty::Named(result.into())),
                },
            );
        }
        let g = grammar().with_module_functions("hidden", &api)?;
        let choices = |s: &str| g.choices(s.as_bytes()).map(|c| c.legal.clone());
        assert_eq!(choices("fn f(){let v:u16=hidden::g"), Some(vec![101, 111]));
        assert_eq!(choices("fn f(){let v:u16=hidden::get"), Some(vec![40]));
        assert_eq!(
            choices("use hidden as h; fn f(){let v:u32=h::get"),
            Some(vec![95])
        );
        for text in [
            "fn f(){let v:u16=hidden::get(",
            "fn f(){let v=hidden::",
            "fn f(){let v:bool=hidden::",
        ] {
            assert_eq!(choices(text), None);
        }
        Ok(())
    }

    #[test]
    fn unary_local_scope() -> Result<()> {
        let mut api = Catalog::closed();
        api.insert(
            Symbol::new("ext", "f"),
            Ty::Function {
                params: vec![Ty::Named("u16".into())],
                result: Box::new(Ty::Named("u8".into())),
            },
        );
        let g = grammar().with_local_calls("ext", &api)?;
        let prefix = "pub fn go(x:u16,z:u16)->u8 {let x:u32=0;let y:u16=3;let w:u8=ext::f(";
        assert_eq!(g.choices(prefix.as_bytes()).unwrap().legal, [121, 122]);
        assert_eq!(
            g.choices(format!("{prefix}y").as_bytes()).unwrap().legal,
            [41]
        );
        assert!(g.choices(format!("{prefix}y);").as_bytes()).is_none());
        assert!(g.choices(b"fn go(x:u32){let w:u8=ext::f(").is_none());
        Ok(())
    }

    #[test]
    fn typed_paths_keep_shared_prefixes() -> Result<()> {
        let mut api = Catalog::closed();
        api.insert(Symbol::new("crate", "FOO"), Ty::Named("bool".into()));
        api.insert(Symbol::new("crate", "FOOBAR"), Ty::Named("u32".into()));
        let g = grammar().with_crate_constants(&api)?;
        let r = g.choices(b"fn f(){let b: bool = crate::").unwrap();
        assert_eq!(r.legal, [b'F' as u32, 128]);
        assert!(r.all.contains(&129));
        assert_eq!(
            g.choices(b"fn f(){let x:u32=crate::FOO").unwrap().legal,
            [b'B' as u32]
        );
        assert!(
            g.choices(b"fn f(){let b:bool=crate::FOO")
                .unwrap()
                .legal
                .contains(&(b';' as u32))
        );
        assert_eq!(g.before_reference(b"fn f(){let b:bool=", &[32, 130, 58]), 1);
        let plan = g.plan(b"fn f(){let b:bool=", &[32, 130, 58, 58, 129, 32]);
        assert_eq!(plan.proposals(), 4);
        assert!(!plan.active(0, 2));
        assert!(plan.active(2, 3));
        assert_eq!(plan.0[4].as_ref().unwrap().legal, [70, 128]);
        let plan = g.plan(b"fn f(){let b:bool=crate::", &[128, 32]);
        assert_eq!(plan.proposals(), 2);
        assert!(!plan.active(1, 2));
        for text in [
            "fn f() -> bool {return crate::",
            "fn f(){const X:bool=crate::",
            "fn f(){let x:bool=ok && crate::",
            "fn f(){let x:bool=ok || crate::",
        ] {
            assert_eq!(
                g.choices(text.as_bytes()).unwrap().legal,
                [70, 128],
                "{text}"
            );
        }
        for text in [
            "fn f() -> bool {let f = || { return crate::",
            "fn f(){let x:bool=&&crate::",
            "fn f(){let x:bool=//crate::",
            "fn f(){let x:bool=/*crate::",
            "fn f()->bool{returncrate::",
            "fn f(){let b:bool=crate::FOO;",
            "fn f(){let x=crate",
            "fn f(){let x:Other=crate",
            "fn f(){// let x:bool=crate",
            "fn f(){m!{let x:bool=crate",
            "fn f(){let s=\"let x:bool=crate",
        ] {
            assert!(g.choices(text.as_bytes()).is_none(), "{text}");
        }
        Ok(())
    }

    #[test]
    fn qualified_constants() -> Result<()> {
        let mut api = Catalog::closed();
        api.insert(
            Symbol::new("std::f32::consts", "PI"),
            Ty::Named("f32".into()),
        );
        api.insert(Symbol::new("dep", "FOO"), Ty::Named("bool".into()));
        let g = grammar()
            .with_module_constants("dep", &api)?
            .with_module_constants("std::f32::consts", &api)?;
        let alias = b"use std::f32::{consts as nums};fn f(){let x:f32=nums::";
        assert_eq!(g.choices(alias).unwrap().legal, [80]);
        assert!(
            g.choices(b"use std::f32::consts as nums; fn f(){use dep as nums;let x:f32=nums::")
                .is_none()
        );
        assert_eq!(
            g.choices(b"use std::f32::consts as nums;fn f(){{use dep as nums;}let x:f32=nums::")
                .unwrap()
                .legal,
            [80]
        );
        assert_eq!(
            g.choices(b"const X:f32=std::f32::consts::").unwrap().legal,
            [80]
        );
        assert_eq!(
            g.choices(b"fn f(){let b:bool=dep::").unwrap().legal,
            [70, 128]
        );
        for prefix in [
            "fn f(){let x:bool=dep",
            "fn f(){let x:bool=mydep::",
            "fn f(){let x:bool=other::dep::",
            "fn f(){let x:bool=dep::UNKNOWN",
        ] {
            assert!(g.choices(prefix.as_bytes()).is_none());
        }
        Ok(())
    }

    #[test]
    fn completeness_and_unknown_types() -> Result<()> {
        assert!(grammar().with_crate_constants(&Catalog::default()).is_err());
        let mut api = Catalog::closed();
        api.insert(Symbol::new("crate", "X"), Ty::Unknown);
        let g = grammar().with_crate_constants(&api)?;
        assert_eq!(
            g.choices(b"fn f(){let x:bool=crate::").unwrap().legal,
            [b'X' as u32]
        );
        Ok(())
    }
}
