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
            let mut gpu = DagSession::new(model, &dag, 512)?;
            assert!(gpu.generate(prompt.get_ids(), 3).is_err());
            let mut times = Vec::new();
            for i in 0..8 {
                let start = Instant::now();
                let actual = gpu.generate(prompt.get_ids(), 96)?;
                if i > 0 {
                    times.push(start.elapsed());
                }
                assert_eq!(actual, ids);
            }
            times.sort();
            println!(
                "pest DAG paths={}..={} width={} median={:?}",
                dag.min_tokens(),
                dag.max_tokens(),
                dag.max_choices(),
                times[3]
            );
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
