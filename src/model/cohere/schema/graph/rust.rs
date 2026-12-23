//! Open Rust source files: model tokens are byte strings, not Rust tokens.
//! Re-lex candidate prefixes so split literals, nested comments and lifetimes
//! are treated according to Rust's lexer. Only stop on a parsed source file.
use super::*;
use ra_ap_parser::{Edition, LexedStr, Step, SyntaxKind::*, TopEntryPoint};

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
    bytes: HashMap<u32, Vec<u8>>,
    stops: HashSet<u32>,
}

impl RustGrammar {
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
        Ok(Self { bytes, stops })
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
            let mut scores = projection
                .output
                .clone()
                .try_to_data()?
                .try_to_vec::<f32>()?;
            let mut chosen = None;
            for _ in 0..128 {
                let mut best = f32::NEG_INFINITY;
                let mut id = 0;
                for (i, &score) in scores.iter().enumerate() {
                    if score > best {
                        best = score;
                        id = i as u32;
                    }
                }
                ensure!(best.is_finite(), "no finite candidate");
                let piece = self.schema.bytes.get(&id);
                let fence = piece.is_some_and(|p| closing_fence(&bytes, p));
                if self.schema.stops.contains(&id) || fence {
                    if accepts(&bytes, true) {
                        return Ok(RustOutput {
                            source: String::from_utf8(bytes)?,
                            ids,
                            rejected,
                        });
                    }
                } else if let Some(piece) = piece {
                    let len = bytes.len();
                    bytes.extend_from_slice(piece);
                    if accepts(&bytes, false) {
                        chosen = Some(id);
                        break;
                    }
                    bytes.truncate(len);
                }
                rejected += 1;
                scores[id as usize] = f32::NEG_INFINITY;
            }
            ids.push(chosen.context("no valid Rust continuation among 128 candidates")?);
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
