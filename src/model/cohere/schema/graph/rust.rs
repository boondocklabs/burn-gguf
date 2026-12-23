//! Open Rust source files: model tokens are byte strings, not Rust tokens.
//! Re-lex candidate prefixes so split literals, nested comments and lifetimes
//! are treated according to Rust's lexer. Only stop on a parsed source file.
use super::*;
use ra_ap_parser::{Edition, LexedStr, Step, SyntaxKind::*, TopEntryPoint};

mod imports;
mod projection;
mod rustdoc;
mod semantics;
pub use projection::ProjectionStats;
pub use rustdoc::RustdocSymbols;
pub(in crate::model::cohere) use semantics::Cursor as RustCursor;
pub use semantics::RustSemantics;

const EDITION: Edition = Edition::Edition2024;

fn accepts(bytes: &[u8], end: bool) -> bool {
    let text = match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) if !end && e.error_len().is_none() => {
            std::str::from_utf8(&bytes[..e.valid_up_to()]).unwrap()
        }
        Err(_) => return false,
    };
    let lex = LexedStr::new(EDITION, text);
    let mut stack = Vec::new();
    let mut last = None;
    for i in 0..lex.len() {
        let kind = lex.kind(i);
        if kind.is_trivia() {
            continue;
        }
        // Check the start of each top-level item even when a single model
        // token spans the previous item and the next one. A brace may close
        // a use tree or const expression, so confirm that boundary first.
        // An unfinished keyword can still grow into a macro identifier.
        if !end && stack.is_empty() && matches!(last, None | Some(SEMICOLON | R_CURLY)) {
            let invalid = matches!(
                kind,
                INT_NUMBER | FLOAT_NUMBER | L_PAREN | L_BRACK | L_CURLY
            ) || (i + 1 < lex.len()
                && matches!(
                    kind,
                    LET_KW | RETURN_KW | IF_KW | WHILE_KW | MATCH_KW | BREAK_KW | CONTINUE_KW
                ));
            if invalid && (last != Some(R_CURLY) || accepts(&bytes[..lex.text_start(i)], true)) {
                return false;
            }
        }
        last = Some(kind);
        match kind {
            L_PAREN => stack.push(R_PAREN),
            L_CURLY => stack.push(R_CURLY),
            L_BRACK => stack.push(R_BRACK),
            R_PAREN | R_CURLY | R_BRACK if stack.pop() != Some(kind) => return false,
            ERROR if lex.text(i).contains('`') => return false,
            _ => (),
        }
    }
    // Partial tokens can still change kind. Parse at top-level semicolons and stops.
    if !end && (!stack.is_empty() || last != Some(SEMICOLON) || lex.errors().next().is_some()) {
        return true;
    }
    if !stack.is_empty() || lex.errors().next().is_some() {
        return false;
    }
    let parsed = TopEntryPoint::SourceFile.parse(&lex.to_input(EDITION));
    !parsed.iter().any(|step| matches!(step, Step::Error { .. }))
}

fn closing_fence(source: &[u8], piece: &[u8]) -> bool {
    let trimmed = piece.trim_ascii_start();
    trimmed.starts_with(b"```")
        && (piece[..piece.len() - trimmed.len()].contains(&b'\n')
            || source
                .rsplit(|&b| b == b'\n')
                .next()
                .unwrap_or_default()
                .trim_ascii()
                .is_empty())
}

pub struct RustGrammar {
    references: Vec<projection::References>,
    mode: RustSemantics,
    provider: Option<
        std::sync::Arc<dyn crate::model::cohere::schema::semantic::SymbolProvider + Send + Sync>,
    >,
    bytes: HashMap<u32, Vec<u8>>,
    stops: HashSet<u32>,
}

impl RustGrammar {
    /// Return pieces whose cumulative prefixes pass the same checks as
    /// decoding. A fence or stop also ends lookahead. Only North may stop.
    pub(in crate::model::cohere) fn screen<'a>(
        &'a self,
        prefix: &[u8],
        draft: &[u32],
    ) -> Vec<&'a [u8]> {
        let mut scratch = prefix.to_vec();
        let mut pieces = Vec::with_capacity(draft.len());
        for id in draft {
            let Some(piece) = self.bytes.get(id) else {
                break;
            };
            if self.stops.contains(id) || closing_fence(&scratch, piece) {
                break;
            }
            scratch.extend_from_slice(piece);
            if !accepts(&scratch, false) {
                break;
            }
            pieces.push(piece.as_slice());
        }
        pieces
    }

    // Only fetch a verifier row when its GPU winner violates the grammar.
    // None means a valid stop. Never mutate the prefix on rejection.
    pub(in crate::model::cohere) fn select(
        &self,
        cursor: &mut RustCursor,
        bytes: &mut Vec<u8>,
        rejected: &mut usize,
        mut winner: Option<u32>,
        scores: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<Option<u32>> {
        let mut load = Some(scores);
        let mut row = if winner.is_none() {
            load.take().unwrap()()?
        } else {
            Vec::new()
        };
        for _ in 0..128 {
            let id = if let Some(id) = winner.take() {
                id
            } else {
                let mut best = f32::NEG_INFINITY;
                let mut id = 0;
                for (i, &score) in row.iter().enumerate() {
                    if score > best {
                        best = score;
                        id = i as u32;
                    }
                }
                ensure!(best.is_finite(), "no finite candidate");
                id
            };
            let piece = self.bytes.get(&id);
            // Paired benchmark control: keep the same graphs and fence boundary.
            #[cfg(test)]
            if self.mode == RustSemantics::Unconstrained {
                if self.stops.contains(&id) || piece.is_some_and(|p| closing_fence(bytes, p)) {
                    return Ok(None);
                }
                bytes.extend_from_slice(piece.context("non-source token")?);
                return Ok(Some(id));
            }
            if self.stops.contains(&id) || piece.is_some_and(|p| closing_fence(bytes, p)) {
                if accepts(bytes, true) {
                    return Ok(None);
                }
            } else if let Some(piece) = piece {
                let len = bytes.len();
                bytes.extend_from_slice(piece);
                if accepts(bytes, false) && cursor.advance(bytes, piece)? {
                    return Ok(Some(id));
                }
                bytes.truncate(len);
            }
            *rejected += 1;
            if let Some(fetch) = load.take() {
                row = fetch()?;
            }
            row[id as usize] = f32::NEG_INFINITY;
        }
        bail!("no valid Rust continuation among 128 candidates")
    }

    /// Use North's reversible ByteLevel alphabet, including the original
    /// bytes of tokens that are individually invalid UTF-8.
    pub fn new(tokenizer: &Tokenizer) -> Result<Self> {
        ensure!(
            matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_))),
            "expected ByteLevel decoder"
        );
        let mut next = 256;
        let alphabet: HashMap<char, u8> = (0..=255u8)
            .map(|b| {
                let code = match b {
                    b'!'..=b'~' | 161..=172 | 174..=255 => u32::from(b),
                    _ => {
                        next += 1;
                        next - 1
                    }
                };
                (char::from_u32(code).unwrap(), b)
            })
            .collect();
        let stops: HashSet<_> = ["<|END_TEXT|>", "<|END_OF_TURN_TOKEN|>", "<EOS_TOKEN>"]
            .into_iter()
            .filter_map(|s| tokenizer.token_to_id(s))
            .collect();
        ensure!(!stops.is_empty(), "missing North stop tokens");
        let added = tokenizer.get_added_tokens_decoder();
        let mut bytes = HashMap::new();
        for (word, id) in tokenizer.get_vocab(false) {
            if word.is_empty() || added.contains_key(&id) {
                continue;
            }
            let piece = word
                .chars()
                .map(|c| alphabet.get(&c).copied())
                .collect::<Option<Vec<_>>>()
                .context("invalid ByteLevel vocabulary")?;
            bytes.insert(id, piece);
        }
        Ok(Self {
            bytes,
            stops,
            references: vec![],
            mode: RustSemantics::Off,
            provider: None,
        })
    }
}

pub struct RustOutput {
    pub source: String,
    pub ids: Vec<u32>,
    pub rejected: usize,
}

impl<'a> NorthSchemaSession<'a, RustGrammar> {
    pub fn for_rust(
        model: &'a NorthMiniCode,
        grammar: &'a RustGrammar,
        capacity: usize,
    ) -> Result<Self> {
        let device = model.final_norm.gamma.val().device();
        ensure!(
            grammar.stops.iter().all(|&id| (id as usize) < model.vocab),
            "invalid stop token"
        );
        Self::init(model, grammar, &device, capacity)
    }

    /// Greedy decoding. Rank candidates lazily against the grammar. The
    /// result is syntactically parsed, without type or borrow checking.
    pub fn generate_rust(&mut self, prompt: &[u32], limit: usize) -> Result<RustOutput> {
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
                    || bail!("invalid projected constant"),
                )?;
                ids.push(selected.context("unexpected reference stop")?);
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
                Some(id) => ids.push(id),
                None => {
                    return Ok(RustOutput {
                        source: String::from_utf8(bytes)?,
                        ids,
                        rejected,
                    });
                }
            }
        }
        bail!(
            "no complete Rust file before limit ({} tokens, {rejected} rejections): {}",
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parse_real_modules() {
        for source in [
            include_str!("rust.rs"),
            include_str!("../graph.rs"),
            include_str!("../../schema.rs"),
        ] {
            assert!(accepts(source.as_bytes(), true));
        }
    }

    #[test]
    fn lazy_candidate_fallback() -> Result<()> {
        let mut semantics = RustCursor::default();
        let grammar = RustGrammar {
            references: vec![],
            mode: RustSemantics::Off,
            provider: None,
            bytes: HashMap::from([(0, b"]".to_vec()), (1, b"}".to_vec()), (2, b"42".to_vec())]),
            stops: HashSet::from([3]),
        };
        let mut bytes = b"fn f() {".to_vec();
        let mut rejected = 0;
        assert_eq!(grammar.screen(&bytes, &[2, 0, 1]), [b"42".as_slice()]);
        assert_eq!(grammar.screen(&bytes, &[1, 3, 2]), [b"}".as_slice()]);
        let id = grammar.select(&mut semantics, &mut bytes, &mut rejected, Some(0), || {
            Ok(vec![5., 3., 2., 4.])
        })?;
        assert_eq!(id, Some(1));
        assert_eq!(rejected, 2);
        assert_eq!(bytes, b"fn f() {}");
        assert_eq!(
            grammar.select(
                &mut semantics,
                &mut bytes,
                &mut rejected,
                Some(3),
                || panic!("accepted stop should skip readback")
            )?,
            None
        );
        Ok(())
    }

    #[test]
    fn rust_prefixes() {
        assert!(!closing_fence(b"//! ", b"```"));
        assert!(closing_fence(b"fn f() {}\n", b"```"));
        let source = r##"#![allow(dead_code)]
        /* } /* [ */ */ macro_rules! foo { ($e:expr) => { $e } }
        struct S<'a, T>(&'a T); /* nested /* [ */ */
        impl<'a, T> S<'a, T> { fn get(&self) -> &T { self.0 } }
        async fn demo() { let π = foo!(r#" } ] "#); println!("{}", π); }
        fn main() {}"##;
        for n in 0..=source.len() {
            assert!(accepts(&source.as_bytes()[..n], false), "prefix {n}");
        }
        assert!(accepts(source.as_bytes(), true));
        assert!(!accepts(b"fn main() {", true));
        assert!(!accepts(b"fn main() {]", false));
        assert!(!accepts(b"fn main() { let = ; }", true));
        assert!(!accepts(b"let foo = 1;", false));
        assert!(!accepts(b"fn main() {} let ", false));
        assert!(!accepts(b"use std::env; 42", false));
        assert!(accepts(b"fn main() {} let", false));
        assert!(accepts(b"letter! { let x = 1; }", false));
        assert!(accepts(b"const V: u32 = S { a: 1 }", false));
    }
}

#[cfg(test)]
mod benchmark;
#[cfg(test)]
mod quality;
