//! Inventory-specific test policy. Only the expected string in a failed
//! generated test may change. Independent behavior checks stay out of band.
use super::*;
use crate::model::cohere::dspark::RustTestGuide;
use std::{
    io::Write,
    process::{Command, Stdio},
};

pub(super) struct InventoryGuide(pub std::sync::Arc<RustdocSymbols>);

fn fixture<'a>(source: &'a str, name: &str) -> Result<(&'a str, std::ops::Range<usize>)> {
    let name = name.strip_prefix("tests::").context("unexpected module")?;
    let start = source
        .find(&format!("fn {name}()"))
        .context("missing test")?;
    let body = source[start..]
        .split_once("\n    }")
        .context("missing test end")?
        .0;
    let expected = body.find("let expected =").context("missing expectation")?;
    let lex = LexedStr::new(EDITION, &body[expected..]);
    let i = (0..lex.len())
        .take_while(|&i| lex.kind(i) != SEMICOLON)
        .find(|&i| lex.kind(i) == STRING)
        .context("missing expected literal")?;
    let pos = start + expected + lex.text_start(i);
    Ok((body, pos..pos + lex.text(i).len()))
}

impl RustTestGuide for InventoryGuide {
    fn failures(&mut self, source: &str) -> Result<Vec<String>> {
        let mut child = Command::new("python3")
            .args([
                "src/model/cohere/schema/graph/rust/quality/evaluate.py",
                "feedback",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        child.stdin.take().unwrap().write_all(source.as_bytes())?;
        let out = child.wait_with_output()?;
        ensure!(out.status.success(), "test runner failed");
        let line = String::from_utf8(out.stdout)?;
        let mut fields = line.split_whitespace();
        let passed: usize = fields.next().context("missing test summary")?.parse()?;
        let failures = fields.map(str::to_owned).collect::<Vec<_>>();
        ensure!(passed + failures.len() >= 8, "missing inventory tests");
        Ok(failures)
    }

    fn instructions(&self, source: &str, failed: &[String]) -> Result<String> {
        let codes = self.codes()?;
        let mut prompt = format!(
            "Write one Rust code fence. Identify the numeric ELF code for each group in each failed test. The dependency binary::elf defines these SHT_ values: {codes:?}. Each input row has name, kind, size. Each group has count and sum. Match groups to input kinds by their counts and sums. Preserve the given group order, do not sort. Output one array per test using only the documented numeric codes.\n"
        );
        for (i, name) in failed.iter().enumerate() {
            let (body, range) = fixture(source, name)?;
            let input = body.split_once("let result").context("missing input")?.0;
            let expected = syn::parse_str::<syn::LitStr>(&source[range])?.value();
            let groups = expected
                .lines()
                .filter(|line| !line.starts_with("TOTAL "))
                .map(|line| {
                    line.split_once(' ')
                        .context("missing count")
                        .map(|(_, s)| s)
                })
                .collect::<Result<Vec<_>>>()?;
            prompt.push_str(&format!("{input}\nGroups (count and sum) in order: {groups:?}\nconst CODES_{i}: [u32; {}] = [/* fill in */];\n",groups.len()));
        }
        prompt.push_str("Output only the const CODES_ declarations with integer literals, no comments or other code.");
        Ok(prompt)
    }

    fn apply(&self, source: &str, proposal: &str, failed: &[String]) -> Result<String> {
        correct_codes(source, proposal, failed, &self.codes()?)
    }
}

fn correct_codes(
    source: &str,
    proposal: &str,
    failed: &[String],
    codes: &std::collections::BTreeMap<&str, u32>,
) -> Result<String> {
    let file = syn::parse_file(proposal)?;
    ensure!(
        file.items.len() == failed.len(),
        "wrong number of corrections"
    );
    let mut edits = vec![];
    for (i, (item, name)) in file.items.iter().zip(failed).enumerate() {
        let syn::Item::Const(c) = item else {
            bail!("expected const")
        };
        ensure!(
            c.ident == format!("CODES_{i}"),
            "unexpected correction name"
        );
        let syn::Expr::Array(array) = c.expr.as_ref() else {
            bail!("expected array")
        };
        let (_, range) = fixture(source, name)?;
        let old = syn::parse_str::<syn::LitStr>(&source[range.clone()])?.value();
        let mut lines = old.lines().collect::<Vec<_>>();
        let total = lines
            .pop()
            .filter(|s| s.starts_with("TOTAL "))
            .context("missing TOTAL")?;
        ensure!(lines.len() == array.elems.len(), "wrong group count");
        let mut rows = std::collections::BTreeMap::new();
        for (row, expr) in lines.into_iter().zip(&array.elems) {
            let syn::Expr::Lit(e) = expr else {
                bail!("expected literal")
            };
            let syn::Lit::Int(n) = &e.lit else {
                bail!("expected integer")
            };
            let code = n.base10_parse::<u32>()?;
            ensure!(codes.values().any(|&v| v == code), "unknown code");
            let (_, tail) = row.split_once(' ').context("missing row")?;
            ensure!(rows.insert(code, tail).is_none(), "duplicate code");
        }
        let mut new = String::new();
        for (code, tail) in rows {
            new.push_str(&format!("{code} {tail}\n"));
        }
        new.push_str(&format!("{total}\n"));
        edits.push((range, format!("{new:?}")));
    }
    edits.sort_by_key(|(r, _)| r.start);
    ensure!(
        edits.windows(2).all(|w| w[0].0.end <= w[1].0.start),
        "overlapping corrections"
    );
    let mut result = source.to_owned();
    for (range, text) in edits.into_iter().rev() {
        result.replace_range(range, &text);
    }
    Ok(result)
}

impl InventoryGuide {
    fn codes(&self) -> Result<std::collections::BTreeMap<&'static str, u32>> {
        ["PROGBITS", "NOBITS", "STRTAB"]
            .into_iter()
            .map(|name| {
                let path = format!("binary::elf::SHT_{name}");
                let value = self
                    .0
                    .integer_value(&path)
                    .context("missing documented value")?;
                Ok((name, value.parse()?))
            })
            .collect()
    }
}

#[test]
fn only_documented_codes_can_change() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let doc = tmp.path().join("share/doc/rust/html/std");
    std::fs::create_dir_all(&doc)?;
    for (name, n) in [("PROGBITS", 21), ("NOBITS", 15), ("STRTAB", 12)] {
        std::fs::write(
            doc.join(format!("constant.SHT_{name}.html")),
            format!(
                r#"<pre class="rust item-decl"><code>pub const SHT_{name}: u32 = {n};</code></pre>"#
            ),
        )?;
    }
    let mut api = RustdocSymbols::new(tmp.path());
    api.index_module("std")?;
    assert_eq!(api.integer_value("std::SHT_PROGBITS"), Some("21"));
    let source = r#"fn fixture() {
        let expected = "0 1 80\n7 1 10\nTOTAL 2 90\n";
        assert_eq!(report(), expected);
    }"#;
    let failed = ["tests::fixture".to_string()];
    let codes = [("PROGBITS", 21), ("NOBITS", 15), ("STRTAB", 12)]
        .into_iter()
        .collect();
    let apply = |items: &str| {
        correct_codes(
            source,
            &format!("const CODES_0:[u32;2]=[{items}];"),
            &failed,
            &codes,
        )
    };
    let result = apply("21,15")?;
    assert_eq!(
        result,
        source.replace("0 1 80\\n7 1 10", "15 1 10\\n21 1 80")
    );
    for bad in ["1,8", "21,21", "21", "21,panic!()"] {
        assert!(apply(bad).is_err());
    }
    Ok(())
}
