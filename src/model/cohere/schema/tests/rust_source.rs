//! Small, non-recursive Rust grammar. All punctuation is literal, including
//! spaces. The model supplies operands, comparison and both result expressions.
use super::*;
use crate::{ChatMessage, GenerationOptions, model::chat_template::ChatTemplate};

#[derive(Facet)]
#[repr(u8)]
#[allow(dead_code)]
enum Operand {
    #[facet(rename = "a")]
    A,
    #[facet(rename = "b")]
    B,
}

#[derive(Facet)]
#[repr(u8)]
#[allow(dead_code)]
enum Comparison {
    #[facet(rename = "<")]
    Lt,
    #[facet(rename = "<=")]
    Le,
    #[facet(rename = ">")]
    Gt,
    #[facet(rename = ">=")]
    Ge,
}

#[derive(Facet)]
struct Condition {
    left: Operand,
    #[facet(rename = " ")]
    space: (),
    op: Comparison,
    #[facet(rename = " ")]
    gap: (),
    right: Operand,
}

#[derive(Facet)]
struct Function {
    #[facet(rename = "pub const fn choose(a: i32, b: i32) -> i32 { if ")]
    header: (),
    condition: Condition,
    #[facet(rename = " { ")]
    then: (),
    yes: Operand,
    #[facet(rename = " } else { ")]
    otherwise: (),
    no: Operand,
    #[facet(rename = " } }")]
    end: (),
}

#[test]
fn rust_grammar() -> Result<()> {
    let re = regex::Regex::new(&format!(r"\A{}\z", syntax(Function::SHAPE)?))?;
    let source = "pub const fn choose(a: i32, b: i32) -> i32 { if a <= b { a } else { b } }";
    assert!(re.is_match(source));
    assert!(!re.is_match(&source.replace("<=", "=")));
    assert!(!re.is_match(&source.replace("{ b }", "{ c }")));
    assert!(!re.is_match(&source[..source.len() - 1]));
    syn::parse_str::<syn::ItemFn>(source)?;
    Ok(())
}

pub(super) fn generate_rust(
    model: &NorthMiniCode,
    loader: &GgufLoader,
    tokenizer: &Tokenizer,
    device: &Device,
) -> Result<()> {
    let template = ChatTemplate::from_gguf(loader)?;
    let schema = NorthSchema::compile_syntax::<Function>(tokenizer, device)?;
    let mut passed = true;
    #[cfg(feature = "cuda")]
    let mut reused = None;
    for task in ["min", "max"] {
        let prompt = rust_prompt(&template, tokenizer, task)?;
        let mut sampler = Sampler::new(
            crate::sampling::Options {
                temperature: 0.,
                repeat_penalty: 1.,
                ..Default::default()
            },
            &[],
        )?;
        let ids = compare_generation(model, prompt.get_ids(), &schema, &mut sampler, true)?;
        #[cfg(feature = "cuda")]
        if crate::target::Target::of(device) == crate::target::Target::Cuda {
            let peg =
                NorthSchema::compile_pest(include_str!("choose.pest"), "file", tokenizer, device)?;
            let dag = SyntaxDag::from_schema(&peg)?;
            benchmark_dag(model, &dag, prompt.get_ids(), Some(&ids))?;
            if task == "min" {
                // Two model choices separated by a deterministic Rust body.
                // Encode that body once to test a single legal tokenization.
                let text = "(a: u32, b: u32) -> u32 {\n    let left = a.rotate_left(5).wrapping_add(b);\n    let right = b.rotate_right(3).wrapping_add(a);\n    left ^ right\n}\n// ";
                let body = tokenizer.encode(text, false).map_err(anyhow::Error::msg)?;
                let a = tokenizer.token_to_id("a").unwrap();
                let b = tokenizer.token_to_id("b").unwrap();
                let mut input = prompt.get_ids().to_vec();
                input.extend(
                    tokenizer
                        .encode("fn ", false)
                        .map_err(anyhow::Error::msg)?
                        .get_ids(),
                );
                // Forced prefix, choice and terminal suffix, with reuse
                // after truncating during a forced run.
                let tiny = SyntaxDag::new(
                    vec![
                        vec![(a, 1)],
                        vec![(b, 2)],
                        vec![(a, 3), (b, 3)],
                        vec![(a, 4)],
                        vec![],
                    ],
                    device,
                )?;
                let mut check = DagSession::new(model, &tiny, 512)?;
                assert!(check.generate(&input, 1).is_err());
                let output = check.generate(&input, 4)?;
                assert!(output == [a, b, a, a] || output == [a, b, b, a]);
                assert_eq!(output, check.generate(&input, 4)?);
                drop(check);
                for length in [2, 4, 8, 16, body.len()] {
                    let mut nodes = vec![vec![]];
                    for &id in &body.get_ids()[..length] {
                        nodes.push(vec![(id, nodes.len() + 1)]);
                    }
                    let end = nodes.len() + 1;
                    nodes[0] = vec![(a, 1), (b, 1)];
                    nodes.push(vec![(a, end), (b, end)]);
                    nodes.push(vec![]);
                    benchmark_dag(model, &SyntaxDag::new(nodes, device)?, &input, None)?;
                }
            }
        }
        // A graph captured for minimum must also see the changed prompt
        // for maximum. Check recovery from a truncated reply on that cache.
        #[cfg(feature = "cuda")]
        if crate::target::Target::of(device) == crate::target::Target::Cuda {
            if reused.is_none() {
                reused = Some(NorthSchemaSession::new(model, &schema, 512)?.with_prefill_chunk(31));
            }
            let session = reused.as_mut().unwrap();
            sampler.reset();
            let err = session
                .generate(prompt.get_ids(), &mut sampler, &mut rand::rng(), 8)
                .unwrap_err();
            assert!(err.to_string().contains("incomplete schema"));
            sampler.reset();
            assert_eq!(
                session.generate(prompt.get_ids(), &mut sampler, &mut rand::rng(), 96)?,
                ids
            );
        }
        let source = tokenizer.decode(&ids, false).map_err(anyhow::Error::msg)?;
        println!("{task} ({} tokens): {source}", ids.len());
        syn::parse_str::<syn::ItemFn>(&source)?;
        // Never execute generated code. The grammar is closed, and the
        // compiler checks every assertion during constant evaluation.
        let mut file = source;
        for (a, b) in [
            (1, 2),
            (2, 1),
            (-1, -1),
            (i32::MIN, i32::MAX),
            (i32::MAX, i32::MIN),
        ] {
            let expected = if task == "min" { a.min(b) } else { a.max(b) };
            file.push_str(&format!(
                "\nconst _: () = assert!(choose({a}, {b}) == {expected});"
            ));
        }
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("check.rs"), file)?;
        passed &= std::process::Command::new("rustc")
            .current_dir(dir.path())
            .args([
                "--edition=2024",
                "--crate-type=lib",
                "--emit=metadata",
                "check.rs",
            ])
            .status()?
            .success();
    }
    ensure!(passed, "generated function failed compile-time checks");
    Ok(())
}

#[cfg(feature = "cuda")]
fn benchmark_dag(
    model: &NorthMiniCode,
    dag: &SyntaxDag,
    prompt: &[u32],
    expected: Option<&[u32]>,
) -> Result<()> {
    let mut old = DagSession::build(model, dag, 512, true)?;
    let mut gpu = DagSession::new(model, dag, 512)?;
    assert!(gpu.generate(prompt, 3).is_err());
    let reference = old.decode(prompt, 96, false, 0)?;
    if let Some(ids) = expected {
        assert_eq!(reference, ids);
    }
    let mut times = [vec![], vec![], vec![], vec![]];
    for i in 0..8 {
        for j in 0..4 {
            let k = (i + j) % 4;
            let start = Instant::now();
            let ids = match k {
                0 => old.decode(prompt, 96, false, 0)?,
                1 => gpu.decode(prompt, 96, false, 0)?,
                2 => gpu.decode(prompt, 96, true, usize::MAX)?,
                // Sweep the forced-run crossover, including spans below
                // the production cutoff.
                _ if dag.max_tokens() == 4 => gpu.decode(prompt, 96, true, 2)?,
                _ => gpu.generate(prompt, 96)?,
            };
            let elapsed = start.elapsed();
            assert_eq!(reference, ids, "DAG variant {k}");
            if i > 0 {
                times[k].push(elapsed);
            }
        }
    }
    let medians = times.map(|mut v| {
        v.sort();
        v[3]
    });
    println!(
        "DAG prompt={} paths={}..={} width={} tokens={} split/combined/skip/batch={medians:?}",
        prompt.len(),
        dag.min_tokens(),
        dag.max_tokens(),
        dag.max_choices(),
        reference.len()
    );
    Ok(())
}

fn rust_prompt(
    template: &ChatTemplate,
    tokenizer: &Tokenizer,
    task: &str,
) -> Result<tokenizers::Encoding> {
    let text = format!(
        "Write only Rust source for pub const fn choose(a: i32, b: i32) -> i32. \
             Return the {task}imum of a and b using if and else."
    );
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
        .encode(prompt, false)
        .map_err(anyhow::Error::msg)?;
    Ok(prompt)
}

/// Isolate one graph session for Nsight. Exclude loading, capture and the
/// first request from latency samples. Never time with tracing enabled.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires North weights and CUDA"]
fn profile_dag() -> Result<()> {
    let device = Device::cuda(0);
    let loader = GgufLoader::open(&std::env::var("NORTH_GGUF")?)?;
    let tokenizer =
        Tokenizer::from_file(std::env::var("NORTH_TOKENIZER")?).map_err(anyhow::Error::msg)?;
    let mut cfg = NorthConfig::from_gguf(&loader)?;
    cfg.execution.tensor_cores = crate::model::cohere::NorthTensorCores::Fp8Prefill;
    let mut model = NorthMiniCode::new(cfg, &device);
    model.load_gguf(&loader, &device)?;
    let prompt = rust_prompt(&ChatTemplate::from_gguf(&loader)?, &tokenizer, "min")?;
    let runs = std::env::var("NORTH_RUNS")
        .unwrap_or_else(|_| "15".into())
        .parse::<usize>()?;
    ensure!(runs > 0, "need a measured run");
    let grammar = include_str!("choose.pest");
    let schema = NorthSchema::compile_pest(grammar, "file", &tokenizer, &device)?;
    let dag = SyntaxDag::from_schema(&schema)?;
    if std::env::var_os("NORTH_SWEEP").is_some() {
        let max = rust_prompt(&ChatTemplate::from_gguf(&loader)?, &tokenizer, "max")?;
        let prompts = [prompt.get_ids(), max.get_ids()];
        let mut reference = vec![];
        for width in [1, 2, 4, 8] {
            let mut gpu = DagSession::speculative(&model, &dag, 512, width)?;
            assert!(gpu.generate(prompts[0], 9).is_err());
            for (i, p) in prompts.iter().enumerate() {
                let ids = measure(&mut gpu, p, runs, width, "all")?;
                if width == 1 {
                    reference.push(ids)
                } else {
                    assert_eq!(ids, reference[i]);
                }
            }
        }
        let fixed = NorthSchema::compile_pest_literals(grammar, "file", &tokenizer, &device)?;
        let literal = SyntaxDag::from_schema(&fixed)?;
        let mut gpu = DagSession::new(&model, &literal, 512)?;
        for p in prompts {
            let ids = measure(&mut gpu, p, runs, 1, "literals")?;
            let source = tokenizer.decode(&ids, false).map_err(anyhow::Error::msg)?;
            println!("source={source}");
            syn::parse_file(&source)?;
        }
    }
    let chunk = std::env::var("NORTH_LONG_CHUNK")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?;
    if chunk.is_some() || std::env::var_os("NORTH_SWEEP").is_some() {
        // An interior literal run between two independently sampled operands.
        let body = "    let a = a.wrapping_mul(17).wrapping_add(b);\n".repeat(16);
        let grammar = format!(
            r#"file = {{ "fn " ~ ("a" | "b") ~ "(a: u32, b: u32) -> u32 {{\n{body}    " ~ ("a" | "b") ~ "\n}}" }}"#
        );
        let long = NorthSchema::compile_pest_literals(&grammar, "file", &tokenizer, &device)?;
        let long = SyntaxDag::from_schema(&long)?;
        let mut gpu = DagSession::new(&model, &long, 1024)?;
        let mut reference = None;
        let chunks = chunk.as_slice();
        for &chunk in if chunks.is_empty() {
            &[32, 64, 128, 512][..]
        } else {
            chunks
        } {
            gpu = gpu.with_prefill_chunk(chunk);
            let ids = measure(
                &mut gpu,
                prompt.get_ids(),
                runs,
                1,
                &format!("chunk-{chunk}"),
            )?;
            syn::parse_file(&tokenizer.decode(&ids, false).map_err(anyhow::Error::msg)?)?;
            assert_eq!(&ids, reference.get_or_insert_with(|| ids.clone()));
        }
        if chunk.is_none() {
            let mut combined =
                DagSession::speculative(&model, &long, 1024, 8)?.with_prefill_chunk(512);
            assert_eq!(
                combined.generate(prompt.get_ids(), 1024)?,
                reference.unwrap()
            );
        }
        return Ok(());
    }
    let width = std::env::var("NORTH_VERIFY_WIDTH")
        .unwrap_or_else(|_| "1".into())
        .parse()?;
    let mut gpu = DagSession::speculative(&model, &dag, 512, width)?;
    measure(&mut gpu, prompt.get_ids(), runs, width, "profile")?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn measure(
    gpu: &mut DagSession<'_>,
    prompt: &[u32],
    runs: usize,
    width: usize,
    label: &str,
) -> Result<Vec<u32>> {
    let ids = gpu.generate(prompt, 1024)?;
    let mut samples = vec![];
    for _ in 0..runs {
        let start = Instant::now();
        let output = gpu.generate(prompt, 1024)?;
        samples.push(start.elapsed());
        assert_eq!(output, ids);
    }
    samples.sort();
    println!(
        "{label} width={width} replays={} prompt={} tokens={} median={:?} ids={:?}",
        gpu.replays,
        prompt.len(),
        ids.len(),
        samples[runs / 2],
        &ids[..ids.len().min(32)]
    );
    Ok(ids)
}
