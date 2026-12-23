//! Canonical JSON and finite syntax constraints for North's ByteLevel tokenizer.
use super::{NorthMiniCode, prefill};
use crate::{model::decoder::tokens, sampling::Sampler};
use anyhow::{Context, Result, bail, ensure};
use burn::tensor::{Device, Int, Tensor};
use facet::{Facet, Shape, StructKind, Type, UserType};
use regex_automata::{
    Anchored, Input,
    dfa::{Automaton, dense},
};
use std::collections::{HashMap, HashSet};
use tokenizers::{Tokenizer, decoders::DecoderWrapper};

fn literal(name: &str) -> Result<String> {
    ensure!(
        name.bytes().all(|b| b.is_ascii_graphic()),
        "expected printable ASCII name without spaces"
    );
    Ok(regex::escape(&serde_json::to_string(name)?))
}

fn pattern(shape: &Shape) -> Result<String> {
    if shape.is_type::<bool>() {
        return Ok("(?:true|false)".into());
    }
    if shape.is_type::<u8>() {
        return Ok("(?:0|[1-9][0-9]?|1[0-9]{2}|2[0-4][0-9]|25[0-5])".into());
    }
    if shape.is_type::<u32>() {
        // Equal-length decimal prefixes are ordered lexicographically.
        let max = u32::MAX.to_string();
        let mut choices = vec!["0".into(), "[1-9][0-9]{0,8}".into(), max.clone()];
        for (i, digit) in max.bytes().enumerate() {
            let low = u8::from(i == 0);
            let high = digit - b'0';
            if low < high {
                choices.push(format!(
                    "{}[{}-{}][0-9]{{{}}}",
                    &max[..i],
                    low,
                    high - 1,
                    max.len() - i - 1
                ));
            }
        }
        return Ok(format!("(?:{})", choices.join("|")));
    }
    if shape.is_type::<String>() {
        return Ok(r#""(?:[ !#-\[\]-~]|\\["\\nrt])*""#.into());
    }
    match shape.ty {
        Type::User(UserType::Struct(s)) if s.kind == StructKind::Struct => {
            let mut names = HashSet::new();
            let mut fields = vec![];
            for f in s.fields {
                ensure!(
                    !f.is_flattened()
                        && !f.should_skip_serializing_unconditional()
                        && !f.should_skip_deserializing(),
                    "unsupported field {}",
                    f.name
                );
                ensure!(names.insert(f.effective_name()), "duplicate key");
                fields.push(format!(
                    "{}:{}",
                    literal(f.effective_name())?,
                    pattern(f.shape())?
                ));
            }
            Ok(format!(r"\{{{}\}}", fields.join(",")))
        }
        Type::User(UserType::Enum(e)) => {
            let mut choices = vec![];
            for v in e.variants {
                ensure!(v.data.kind == StructKind::Unit, "expected unit variant");
                choices.push(literal(v.effective_name())?);
            }
            ensure!(!choices.is_empty(), "empty enum");
            Ok(format!("(?:{})", choices.join("|")))
        }
        _ => bail!("unsupported schema type {}", shape.type_identifier),
    }
}

// Syntax is independent of Rust layout. A named unit field inserts a
// literal, a struct concatenates its fields and an enum chooses a branch.
fn syntax(shape: &Shape) -> Result<String> {
    fn terminal(text: &str) -> Result<String> {
        ensure!(
            !text.is_empty() && text.bytes().all(|b| (32..127).contains(&b)),
            "expected nonempty printable ASCII literal"
        );
        Ok(regex::escape(text))
    }
    fn sequence(fields: &[facet::Field]) -> Result<String> {
        ensure!(!fields.is_empty(), "empty production");
        let mut out = String::new();
        for field in fields {
            if field.shape().is_type::<()>() {
                out += &terminal(field.effective_name())?;
            } else {
                out += &syntax(field.shape())?;
            }
        }
        Ok(out)
    }
    match shape.ty {
        Type::User(UserType::Struct(s)) => sequence(s.fields),
        Type::User(UserType::Enum(e)) => {
            let mut choices = vec![];
            for v in e.variants {
                choices.push(if v.data.kind == StructKind::Unit {
                    terminal(v.effective_name())?
                } else {
                    sequence(v.data.fields)?
                });
            }
            ensure!(!choices.is_empty(), "empty choice");
            Ok(format!("(?:{})", choices.join("|")))
        }
        _ => bail!("unsupported production {}", shape.type_identifier),
    }
}

struct State {
    ids: Vec<u32>,
    next: Vec<usize>,
    rows: Option<Tensor<2, Int>>,
}

/// Reusable device-specific plan. Each edge consumes a whole token, even
/// when it spans multiple fields. Terminal states have no outgoing edges.
pub struct NorthSchema {
    states: Vec<State>,
    device: Device,
    vocab: usize,
}

// Stop before any byte decision. A token crossing that boundary would
// silently remove valid strings from the language.
fn literal_prefix(
    dfa: &impl Automaton,
    mut state: regex_automata::util::primitives::StateID,
    limit: usize,
) -> Vec<u8> {
    let mut literal = Vec::new();
    for _ in 0..limit {
        let mut next = (0..128u8).filter(|&b| !dfa.is_dead_state(dfa.next_state(state, b)));
        let Some(b) = next.next() else { break };
        if next.next().is_some() {
            break;
        }
        literal.push(b);
        state = dfa.next_state(state, b);
    }
    literal
}

impl NorthSchema {
    /// Named root struct, declaration order, no whitespace. Supports nested
    /// structs, unit enums, bool, u8, u32 and printable ASCII strings.
    pub fn compile<T: Facet<'static>>(tokenizer: &Tokenizer, device: &Device) -> Result<Self> {
        ensure!(
            matches!(T::SHAPE.ty, Type::User(UserType::Struct(_))),
            "expected root struct"
        );
        Self::from_pattern(pattern(T::SHAPE)?, tokenizer, device)
    }

    /// A finite prefix-free language. Struct fields concatenate, enum variants
    /// alternate. Unit fields and unit variants emit their Facet names verbatim.
    pub fn compile_syntax<T: Facet<'static>>(
        tokenizer: &Tokenizer,
        device: &Device,
    ) -> Result<Self> {
        Self::from_pattern(syntax(T::SHAPE)?, tokenizer, device)
    }

    fn from_pattern(source: String, tokenizer: &Tokenizer, device: &Device) -> Result<Self> {
        Self::compile_pattern(source, tokenizer, device, false)
    }

    fn compile_pattern(
        source: String,
        tokenizer: &Tokenizer,
        device: &Device,
        fixed: bool,
    ) -> Result<Self> {
        ensure!(
            matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_))),
            "expected North ByteLevel decoder"
        );
        let dfa = dense::DFA::new(&format!(r"\A{source}\z"))?;
        let start = dfa.start_state_forward(&Input::new("").anchored(Anchored::Yes))?;
        let mut keys = vec![start];
        let mut index = HashMap::from([(start, 0)]);
        let mut states = vec![];
        // Decode North ByteLevel whitespace before indexing ASCII tokens.
        // Group by first byte so fixed punctuation skips most of the vocabulary.
        let added = tokenizer.get_added_tokens_decoder();
        let mut buckets = vec![vec![]; 128];
        let mut vocab = 0;
        for (word, id) in tokenizer.get_vocab(false) {
            if added.contains_key(&id) || word.is_empty() {
                continue;
            }
            let word = word
                .replace('Ġ', " ")
                .replace('Ċ', "\n")
                .replace('ĉ', "\t")
                .replace('č', "\r");
            if word
                .bytes()
                .all(|b| b.is_ascii_graphic() || b.is_ascii_whitespace())
            {
                vocab = vocab.max(id as usize + 1);
                buckets[word.as_bytes()[0] as usize].push((id, word));
            }
        }
        // Canonical literal runs need a byte fallback at every branch.
        // Otherwise a longer token can be the only path to a valid string.
        let max_literal = if fixed {
            ensure!(
                (32..127)
                    .chain([9, 10, 13])
                    .all(|b| buckets[b].iter().any(|(_, w)| w.len() == 1)),
                "canonical literals require byte fallback"
            );
            buckets
                .iter()
                .flatten()
                .map(|(_, w)| w.len())
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        while states.len() < keys.len() {
            let key = keys[states.len()];
            let mut edges = vec![];
            if dfa.is_match_state(dfa.next_eoi_state(key)) {
                ensure!(
                    (0..128).all(|b| dfa.is_dead_state(dfa.next_state(key, b))),
                    "grammar has ambiguous completion"
                );
            } else {
                let literal = literal_prefix(&dfa, key, max_literal);
                let chosen = literal.first().and_then(|&b| {
                    buckets[b as usize]
                        .iter()
                        .filter(|(_, w)| literal.starts_with(w.as_bytes()))
                        .max_by_key(|(id, w)| (w.len(), std::cmp::Reverse(*id)))
                        .map(|(id, _)| *id)
                });
                for (first, bucket) in buckets.iter().enumerate() {
                    let prefix = dfa.next_state(key, first as u8);
                    if dfa.is_dead_state(prefix) {
                        continue;
                    }
                    for (id, word) in bucket {
                        if chosen.is_some_and(|choice| choice != *id) {
                            continue;
                        }
                        let mut end = prefix;
                        for b in word.bytes().skip(1) {
                            end = dfa.next_state(end, b);
                            if dfa.is_dead_state(end) {
                                break;
                            }
                        }
                        if dfa.is_dead_state(end) {
                            continue;
                        }
                        let next = *index.entry(end).or_insert_with(|| {
                            keys.push(end);
                            keys.len() - 1
                        });
                        edges.push((*id, next));
                    }
                }
                ensure!(!edges.is_empty(), "tokenizer cannot complete schema");
            }
            edges.sort_unstable();
            let (ids, next): (Vec<_>, Vec<_>) = edges.into_iter().unzip();
            let rows = if ids.len() > 1 {
                Some(tokens(&ids, device)?)
            } else {
                None
            };
            states.push(State { ids, next, rows });
        }
        Ok(Self {
            states,
            device: device.clone(),
            vocab,
        })
    }
}

impl NorthMiniCode {
    /// Generate one complete constrained output. Use the same tokenizer as the schema.
    /// Forced runs are appended with the next prefill, without projecting them.
    pub fn generate_schema(
        &self,
        prompt: &[u32],
        schema: &NorthSchema,
        sampler: &mut Sampler,
        rng: &mut impl rand::Rng,
        limit: usize,
    ) -> Result<Vec<u32>> {
        self.generate_with_projection(prompt, schema, sampler, rng, limit, |last, rows| {
            let head = self.lm_head.weight.as_ref().context("missing North head")?;
            Ok(head.vocabulary_rows(last, rows))
        })
    }

    fn generate_with_projection(
        &self,
        prompt: &[u32],
        schema: &NorthSchema,
        sampler: &mut Sampler,
        rng: &mut impl rand::Rng,
        limit: usize,
        project: impl Fn(Tensor<2>, Tensor<2, Int>) -> Result<Tensor<2>>,
    ) -> Result<Vec<u32>> {
        self.validate_schema(schema)?;
        let device = &schema.device;
        let mut cache = self.new_cache();
        schema.generate(
            prompt,
            self.context,
            self.vocab,
            sampler,
            rng,
            limit,
            |pending, _, rows| {
                let mut chunks = pending
                    .chunks(self.prefill_chunk_size(pending.len()))
                    .peekable();
                let x = loop {
                    let chunk = chunks.next().context("missing input")?;
                    let x = self.prefill_hidden(tokens(chunk, device)?, device, &mut cache);
                    if chunks.peek().is_none() {
                        break x;
                    }
                };

                let [_, seq, h] = x.dims();
                let last =
                    prefill::input_norm(x.slice([0..1, seq - 1..seq, 0..h]), &self.final_norm);
                let logits = project(last.reshape([1, h]), rows.clone())? * self.logit_scale;
                Ok(logits.try_to_data()?.try_to_vec::<f32>()?)
            },
        )
    }

    fn validate_schema(&self, schema: &NorthSchema) -> Result<()> {
        ensure!(
            schema.vocab <= self.vocab,
            "schema exceeds model vocabulary"
        );
        ensure!(
            self.final_norm.gamma.val().device() == schema.device,
            "schema and model must share a device"
        );
        Ok(())
    }
}

impl NorthSchema {
    fn generate(
        &self,
        prompt: &[u32],
        context: usize,
        vocab: usize,
        sampler: &mut Sampler,
        rng: &mut impl rand::Rng,
        limit: usize,
        mut score: impl FnMut(&[u32], usize, &Tensor<2, Int>) -> Result<Vec<f32>>,
    ) -> Result<Vec<u32>> {
        ensure!(
            !prompt.is_empty()
                && prompt.len() < context
                && prompt.iter().all(|&id| (id as usize) < vocab),
            "invalid prompt"
        );
        let mut pending = prompt.to_vec();
        let mut output = vec![];
        let mut index = 0;
        let mut state = &self.states[index];
        while !state.ids.is_empty() {
            ensure!(
                output.len() < limit.min(context - prompt.len()),
                "incomplete schema at token limit"
            );
            let id = if let Some(rows) = &state.rows {
                let scores = score(&pending, index, rows)?;
                ensure!(scores.len() == state.ids.len(), "wrong candidate count");
                pending.clear();
                sampler.sample_top_k(state.ids.iter().copied().zip(scores), rng)?
            } else {
                state.ids[0]
            };
            let edge = state.ids.binary_search(&id).expect("sampled candidate");
            index = state.next[edge];
            state = &self.states[index];
            sampler.observe(id);
            output.push(id);
            pending.push(id);
        }
        Ok(output)
    }
}

#[cfg(feature = "cuda")]
mod graph;
#[cfg(feature = "cuda")]
pub use graph::{DagSession, NorthSchemaSession, SyntaxDag};

#[cfg(all(feature = "north-rust", feature = "cuda"))]
pub(in crate::model::cohere) use graph::RustCursor;
#[cfg(all(feature = "north-rust", feature = "cuda"))]
pub use graph::{ProjectionStats, RustGrammar, RustOutput, RustSemantics, RustdocSymbols};

mod pest;
pub mod semantic;
#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "cuda"))]
thread_local! {
    pub(super) static ROUTES: std::cell::RefCell<Option<Vec<Tensor<2,Int>>>> = const {std::cell::RefCell::new(None)};
}
