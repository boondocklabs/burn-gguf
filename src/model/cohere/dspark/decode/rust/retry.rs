//! Bounded, compiler-verified retries. Compilation is opt-in. Callers must
//! isolate rustc for untrusted inputs (e.g. include! and proc macros).
use super::RustSession;
use crate::{ChatMessage, GenerationOptions, model::chat_template::ChatTemplate};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
    time::{Duration, Instant},
};
use tokenizers::Tokenizer;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RustDiagnostic {
    pub code: String,
    pub message: String,
    pub line: usize,
    pub span: Option<std::ops::Range<usize>>,
}

#[derive(Default)]
pub struct RustCompiler {
    /// (package name, in-source alias, path to the compiled library)
    pub libraries: Vec<(String, String, PathBuf)>,
}

impl RustCompiler {
    /// Type-check both the binary and cfg(test) items. No linking or execution.
    pub fn check(&self, source: &str) -> Result<Vec<RustDiagnostic>> {
        let mut errors = vec![];
        for tests in [false, true] {
            let mut cmd = Command::new("rustc");
            cmd.args([
                "--crate-name",
                "north_candidate",
                "--edition=2024",
                "--emit=metadata=-",
                "--error-format=json",
                "-",
            ]);
            if tests {
                cmd.arg("--test");
            }
            for (_, name, path) in &self.libraries {
                let lib = path.canonicalize()?;
                cmd.arg("--extern")
                    .arg(format!("{name}={}", lib.display()))
                    .arg("-L")
                    .arg(format!(
                        "dependency={}",
                        lib.parent().context("missing library directory")?.display()
                    ));
            }
            let mut process = cmd
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()?;
            let write = process.stdin.take().unwrap().write_all(source.as_bytes());
            let output = process.wait_with_output()?;
            write?;
            if output.status.success() {
                continue;
            }
            let mut diagnostic = false;
            for line in std::str::from_utf8(&output.stderr)?.lines() {
                let msg: Value = serde_json::from_str(line).context("invalid rustc JSON")?;
                if msg["level"] != "error" {
                    continue;
                }
                let Some(primary) = msg["spans"]
                    .as_array()
                    .and_then(|v| v.iter().find(|s| s["is_primary"] == true))
                else {
                    continue;
                };
                // A trait error inside assert_eq! usually has its primary
                // span in core. Chase macro expansion to the invocation.
                let mut primary = primary;
                while let Some(parent) = primary.get("expansion").and_then(|e| e.get("span")) {
                    primary = parent;
                }
                let d = RustDiagnostic {
                    code: msg["code"]["code"].as_str().unwrap_or("error").into(),
                    message: msg["message"].as_str().unwrap_or_default().into(),
                    line: primary["line_start"].as_u64().unwrap_or(0) as usize,
                    span: if primary["file_name"] == "<anon>" {
                        Some(
                            primary["byte_start"].as_u64().context("missing span")? as usize
                                ..primary["byte_end"].as_u64().context("missing span")? as usize,
                        )
                    } else {
                        None
                    },
                };
                diagnostic = true;
                if !errors.contains(&d) {
                    errors.push(d);
                }
            }
            ensure!(
                diagnostic,
                "rustc failed without a source diagnostic: {}",
                String::from_utf8_lossy(&output.stderr)
                    .chars()
                    .take(512)
                    .collect::<String>()
            );
        }
        Ok(errors)
    }

    // Only edit a compiler-identified path or expression. Work in original
    // byte offsets and recheck every proposal before accepting it.
    fn repair(&self, source: &str, errors: &[RustDiagnostic]) -> String {
        let assertion = regex::Regex::new(
            r"^(?:assert_eq|assert_ne)!\(\s*\w+\s*,\s*(&format!|&?[a-zA-Z_]\w*)\s*[,)(]",
        )
        .unwrap();
        let mut edits = BTreeMap::new();
        for err in errors {
            let Some(span) = &err.span else { continue };
            let Some(word) = source.get(span.clone()) else {
                continue;
            };
            if err.code == "E0433" && source[span.end..].starts_with("::") {
                let mut names = self
                    .libraries
                    .iter()
                    .filter(|(pkg, _, _)| pkg.replace('-', "_") == word);
                if let Some((_, alias, _)) = names.next()
                    && names.next().is_none()
                {
                    edits.insert(span.start, (span.end, alias.clone()));
                }
            }
            if err.code == "E0204" && word == "Copy" {
                // Remove only the offending derive, preserving siblings.
                let before = source[..span.start].trim_end();
                let after = source[span.end..].trim_start();
                if after.starts_with(',') {
                    edits.insert(span.start, (source.len() - after.len() + 1, String::new()));
                } else if before.ends_with(',') {
                    edits.insert(before.len() - 1, (span.end, String::new()));
                } else if let Some(start) = before.strip_suffix("#[derive(")
                    && after.starts_with(")]")
                {
                    edits.insert(start.len(), (source.len() - after.len() + 2, String::new()));
                }
            }
            if err.code == "E0277"
                && err
                    .message
                    .contains("can't compare `String` with `&String`")
                && let Some(m) = assertion.captures(word).and_then(|c| c.get(1))
            {
                let i = span.start + m.start();
                if m.as_str().starts_with('&') {
                    edits.insert(i, (i + 1, String::new()));
                } else {
                    let end = span.start + m.end();
                    edits.insert(end, (end, ".as_str()".into()));
                }
            }
        }
        let mut proposed = source.to_owned();
        for (start, (end, text)) in edits.into_iter().rev() {
            proposed.replace_range(start..end, &text);
        }
        proposed
    }
}

#[derive(Debug)]
pub struct RustAttempt {
    pub generated: usize,
    pub accepted: usize,
    pub compared: usize,
    pub elapsed: Duration,
    pub diagnostics: Vec<RustDiagnostic>,
    pub test_failures: Vec<String>,
}

pub struct CheckedRust {
    pub source: String,
    pub attempts: Vec<RustAttempt>,
}

/// Opt-in, caller-isolated execution and patch policy. A runner error
/// aborts generation. Only failing test names and the supplied instructions
/// enter the next prompt, never arbitrary process output.
pub trait RustTestGuide {
    fn failures(&mut self, source: &str) -> Result<Vec<String>>;
    fn instructions(&self, source: &str, failed: &[String]) -> Result<String>;
    fn apply(&self, source: &str, proposal: &str, failed: &[String]) -> Result<String>;
}

impl RustSession<'_, '_> {
    /// The first speculative pass receives exactly the original user task.
    /// A failed file is never returned as a successful generation. A retry
    /// uses a fresh cursor and repopulates KV from the new request.
    pub fn generate_checked(
        &mut self,
        task: &str,
        template: &ChatTemplate,
        tokenizer: &Tokenizer,
        compiler: &RustCompiler,
        limit: usize,
        retries: usize,
    ) -> Result<CheckedRust> {
        self.generate_tested(task, template, tokenizer, compiler, limit, retries, None)
    }

    /// Share a single bounded budget across compiler and test feedback.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_tested(
        &mut self,
        task: &str,
        template: &ChatTemplate,
        tokenizer: &Tokenizer,
        compiler: &RustCompiler,
        limit: usize,
        retries: usize,
        guide: Option<&mut dyn RustTestGuide>,
    ) -> Result<CheckedRust> {
        checked(compiler, task, retries, guide, |text| {
            let prompt = template.render(
                &[ChatMessage {
                    assistant: false,
                    reasoning: String::new(),
                    text,
                }],
                "",
                GenerationOptions {
                    thinking: Some(false),
                    ..Default::default()
                },
            )?;
            let prompt = tokenizer
                .encode(format!("{prompt}```rust\n"), false)
                .map_err(anyhow::Error::msg)?;
            ensure!(
                limit <= self.inner.end.saturating_sub(prompt.len()),
                "insufficient session capacity for retry"
            );
            #[cfg(test)]
            println!("prompt tokens={}", prompt.len());
            let (out, stats) = self.generate(prompt.get_ids(), limit)?;
            Ok((out.source, out.ids.len(), stats.accepted, stats.compared))
        })
    }
}

fn checked(
    compiler: &RustCompiler,
    task: &str,
    retries: usize,
    mut guide: Option<&mut dyn RustTestGuide>,
    mut generate: impl FnMut(String) -> Result<(String, usize, usize, usize)>,
) -> Result<CheckedRust> {
    let mut attempts = vec![];
    let mut request = Some(task.to_owned());
    let mut prefix = String::new();
    let mut patch: Option<(String, Vec<String>)> = None;
    let mut seen = std::collections::HashSet::new();
    for pass in 0..=retries {
        let start = Instant::now();
        let (suffix, generated, accepted, compared) = match request.take() {
            Some(prompt) => generate(prompt)?,
            None => (String::new(), 0, 0, 0),
        };
        let source = if let Some((original, failures)) = patch.take() {
            guide
                .as_deref()
                .context("missing test policy")?
                .apply(&original, &suffix, &failures)?
        } else {
            format!("{prefix}{suffix}")
        };
        ensure!(
            seen.insert(source.clone()),
            "compiler retry repeated a rejected file"
        );
        let diagnostics = compiler.check(&source)?;
        let test_failures = match guide.as_deref_mut() {
            Some(g) if diagnostics.is_empty() => g.failures(&source)?,
            _ => Vec::new(),
        };
        attempts.push(RustAttempt {
            test_failures: test_failures.clone(),
            generated,
            accepted,
            compared,
            elapsed: start.elapsed(),
            diagnostics,
        });
        let errors = &attempts.last().unwrap().diagnostics;
        #[cfg(test)]
        println!(
            "pass={} generated={} diagnostics={errors:?}",
            pass + 1,
            generated
        );
        if !test_failures.is_empty() {
            ensure!(
                pass < retries,
                "test retry budget exhausted: {test_failures:?}"
            );
            let instructions = guide
                .as_deref()
                .context("missing test policy")?
                .instructions(&source, &test_failures)?;
            request = Some(format!(
                "Failed tests: {}\n{instructions}",
                test_failures.join(", ")
            ));
            prefix.clear();
            patch = Some((source, test_failures));
            continue;
        }
        if errors.is_empty() {
            return Ok(CheckedRust { source, attempts });
        }
        let summary = errors
            .iter()
            .take(12)
            .map(|e| format!("{} line {} {}", e.code, e.line, e.message))
            .collect::<Vec<_>>()
            .join("\n");
        ensure!(
            pass < retries,
            "compiler retry budget exhausted on pass {}: {summary}",
            pass + 1
        );
        let candidate = compiler.repair(&source, errors);
        if errors.iter().any(|e| e.code == "E0601") {
            prefix = format!("{candidate}\n");
            request = Some(format!(
                "{task}\n\nThe previous code is below. Compiler feedback:\n{summary}\n\n```rust\n{candidate}\n```\nOnly output the missing fn main() in a single Rust fence. It will be appended to the existing file. Follow the original requirements. Do not repeat imports or tests."
            ));
        } else if candidate != source && !seen.contains(&candidate) {
            prefix = candidate;
        } else {
            prefix.clear();
            request = Some(format!(
                "{task}\n\nCompiler feedback:\n{summary}\nPrevious file:\n```rust\n{candidate}\n```\nReturn the complete corrected Rust file in one code fence."
            ));
        }
    }
    bail!("unreachable compiler retry state")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repair_copy_and_string_assertion() -> Result<()> {
        let compiler = RustCompiler::default();
        let program = r#"#[derive(Debug, Clone, Copy)]
struct Data { text: String }
fn main(){}
#[test] fn equal() { let x=String::from("x"); let y=&format!("x"); assert_eq!(x,y); }"#;
        let checked = checked(&compiler, "task", 2, None, |_| {
            Ok((program.to_owned(), 1, 0, 0))
        })?;
        assert!(!checked.source.contains("Copy"));
        assert!(checked.source.contains("y.as_str()"));
        assert_eq!(checked.attempts.last().unwrap().generated, 0);
        Ok(())
    }

    #[test]
    fn missing_main_retries_only_the_missing_item() -> Result<()> {
        let mut n = 0;
        let result = checked(&RustCompiler::default(), "task", 1, None, |request| {
            n += 1;
            if n == 1 {
                assert_eq!(request, "task");
                Ok(("fn answer() -> u32 {42}".to_owned(), 1, 0, 0))
            } else {
                assert!(request.contains("E0601"));
                Ok(("fn main(){let _=answer();}".to_owned(), 1, 0, 0))
            }
        })?;
        assert_eq!(result.attempts.len(), 2);
        assert!(result.source.starts_with("fn answer()"));
        Ok(())
    }

    #[test]
    fn reruns_tests_and_bounds_failures() -> Result<()> {
        struct Guide(usize);
        impl RustTestGuide for Guide {
            fn failures(&mut self, _: &str) -> Result<Vec<String>> {
                self.0 += 1;
                Ok(if self.0 == 1 {
                    vec!["example".into()]
                } else {
                    vec![]
                })
            }
            fn instructions(&self, _: &str, _: &[String]) -> Result<String> {
                Ok("repair".into())
            }
            fn apply(&self, _: &str, proposal: &str, _: &[String]) -> Result<String> {
                Ok(proposal.into())
            }
        }
        for retries in [0, 1] {
            let mut guide = Guide(0);
            let result = checked(
                &RustCompiler::default(),
                "task",
                retries,
                Some(&mut guide),
                |prompt| {
                    let source = if prompt == "task" {
                        "fn main(){}"
                    } else {
                        assert!(prompt.contains("example"));
                        "fn main(){let _ = 1;}"
                    };
                    Ok((source.into(), 1, 0, 0))
                },
            );
            assert_eq!(result.is_ok(), retries == 1);
            assert_eq!(guide.0, retries + 1);
        }
        Ok(())
    }

    #[test]
    fn bounded_failures() {
        for retries in [0, 2] {
            let mut n = 0;
            let err = checked(&RustCompiler::default(), "task", retries, None, |_| {
                n += 1;
                Ok(("fn main(){let x:u32=false;}".to_owned(), 1, 0, 0))
            });
            assert!(err.is_err());
            assert_eq!(n, if retries == 0 { 1 } else { 2 });
        }
    }
}
