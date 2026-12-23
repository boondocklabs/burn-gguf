//! Lower the finite, prefix-free fragment of PEG into North's token automaton.
use super::*;
use pest_meta::{ast::Expr, parser, validator};

impl NorthSchema {
    /// Select one tokenization of fixed ASCII text so DAG replay can
    /// prefill longer deterministic spans. Changes the token distribution.
    pub fn compile_pest_literals(
        grammar: &str,
        root: &str,
        tokenizer: &Tokenizer,
        device: &Device,
    ) -> Result<Self> {
        Self::compile_pattern(lower(grammar, root)?, tokenizer, device, true)
    }

    /// Parse a .pest grammar. The selected rule must consume a complete output.
    /// All whitespace is explicit. See INTEGRATION.md for supported operators.
    pub fn compile_pest(
        grammar: &str,
        root: &str,
        tokenizer: &Tokenizer,
        device: &Device,
    ) -> Result<Self> {
        Self::from_pattern(lower(grammar, root)?, tokenizer, device)
    }
}

fn lower(grammar: &str, root: &str) -> Result<String> {
    let pairs =
        parser::parse(parser::Rule::grammar_rules, grammar).map_err(|e| anyhow::anyhow!("{e}"))?;
    let errors = |es: Vec<_>| anyhow::anyhow!("{es:?}");
    validator::validate_pairs(pairs.clone()).map_err(errors)?;
    let rules = parser::consume_rules(pairs).map_err(errors)?;
    let rules: HashMap<_, _> = rules.into_iter().map(|r| (r.name, r.expr)).collect();
    ensure!(
        !rules.contains_key("WHITESPACE") && !rules.contains_key("COMMENT"),
        "implicit PEG skipping unsupported"
    );
    let mut expr = rules.get(root).context("missing root rule")?;
    // pest folds sequences to the left. Strip only outer file anchors.
    if let Expr::Seq(body, end) = expr
        && matches!(end.as_ref(),Expr::Ident(s) if s=="EOI")
    {
        expr = body;
    }
    let mut output = String::new();
    emit(expr, &rules, &mut output, 0, true)?;
    Ok(output)
}

// Return the set of possible first bytes. Every emitted expression consumes
// at least one byte. A choice whose alternatives have disjoint first bytes
// cannot change its result through PEG commitment vs regex backtracking.
fn emit(
    e: &Expr,
    rules: &HashMap<String, Expr>,
    out: &mut String,
    depth: usize,
    initial: bool,
) -> Result<u128> {
    ensure!(
        depth < 128 && out.len() < 65536,
        "recursive or oversized PEG"
    );
    let printable = |s: &str| !s.is_empty() && s.bytes().all(|b| (32..127).contains(&b));
    match e {
        Expr::Str(s) => {
            ensure!(
                !s.is_empty()
                    && s.bytes()
                        .all(|b| (32..127).contains(&b) || matches!(b, b'\r' | b'\n' | b'\t')),
                "expected nonempty ASCII literal"
            );
            out.push_str(&regex::escape(s));
            Ok(1u128 << s.as_bytes()[0])
        }
        Expr::Range(a, b) => {
            ensure!(
                printable(a) && printable(b) && a <= b,
                "invalid ASCII range"
            );
            let (a, b) = (a.as_bytes()[0], b.as_bytes()[0]);
            out.push_str(&format!(r"[\x{a:02x}-\x{b:02x}]"));
            Ok((a..=b).fold(0, |mask, i| mask | (1u128 << i)))
        }
        Expr::Ident(s) => emit(
            rules
                .get(s)
                .with_context(|| format!("unsupported PEG rule {s}"))?,
            rules,
            out,
            depth + 1,
            false,
        ),
        Expr::Seq(a, b) => {
            if initial && matches!(a.as_ref(),Expr::Ident(s) if s=="SOI") {
                return emit(b, rules, out, depth + 1, false);
            }
            let first = emit(a, rules, out, depth + 1, initial)?;
            emit(b, rules, out, depth + 1, false)?;
            Ok(first)
        }
        Expr::Choice(a, b) => {
            out.push_str("(?:");
            let left = emit(a, rules, out, depth + 1, false)?;
            out.push('|');
            let right = emit(b, rules, out, depth + 1, false)?;
            out.push(')');
            ensure!(
                left & right == 0,
                "PEG choices must have disjoint first bytes"
            );
            Ok(left | right)
        }
        Expr::RepExact(body, n) if (1..=1024).contains(n) => {
            out.push_str("(?:");
            let first = emit(body, rules, out, depth + 1, false)?;
            out.push_str(&format!("){{{n}}}"));
            Ok(first)
        }
        _ => bail!("unsupported or unbounded PEG expression"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_stops_before_a_branch() -> Result<()> {
        let dfa = dense::DFA::new(r"\Afn [ab]\(\)\z")?;
        let start = dfa.start_state_forward(&Input::new("").anchored(Anchored::Yes))?;
        assert_eq!(literal_prefix(&dfa, start, 20), b"fn ");
        assert_eq!(literal_prefix(&dfa, start, 2), b"fn");
        let after = |word: &[u8]| word.iter().fold(start, |s, &b| dfa.next_state(s, b));
        assert!(literal_prefix(&dfa, after(b"fn "), 20).is_empty());
        for word in [b"fn a", b"fn b"] {
            assert_eq!(literal_prefix(&dfa, after(word), 20), b"()");
        }
        Ok(())
    }

    #[test]
    fn pest_subset() -> Result<()> {
        let pattern = lower(include_str!("tests/choose.pest"), "file")?;
        let re = regex::Regex::new(&format!(r"\A{pattern}\z"))?;
        assert!(
            re.is_match("pub const fn choose(a: i32, b: i32) -> i32 { if a < b { a } else { b } }")
        );
        assert!(
            !re.is_match(
                "pub const fn choose(a: i32, b: i32) -> i32 { if a + b { a } else { b } }"
            )
        );
        let multiline = lower(r#"file = { "fn f() {\n\t" ~ "x();\n}" }"#, "file")?;
        assert!(regex::Regex::new(&multiline)?.is_match("fn f() {\n\tx();\n}"));
        let digits = lower("file = { ('0'..'9'){2} }", "file")?;
        assert!(regex::Regex::new(&digits)?.is_match("42"));
        for bad in [
            r#"file = { "x"* }"#,
            r#"file = { "xx" | "x" }"#,
            r#"file = { "x" ~ file }"#,
            r#"file = { "a" } WHITESPACE = _{ " " }"#,
            r#"file = { "x"? }"#,
        ] {
            assert!(lower(bad, "file").is_err(), "{bad}");
        }
        Ok(())
    }
}
