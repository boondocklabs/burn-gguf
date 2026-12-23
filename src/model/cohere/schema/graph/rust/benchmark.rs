use super::*;
use crate::{
    ChatMessage, GenerationOptions, GgufLoader,
    model::{
        chat_template::ChatTemplate,
        cohere::{NorthConfig, NorthTensorCores},
    },
};
use std::time::Instant;

const TASK: &str = "Write a complete Rust 2024 command line tool wordlab in a single Rust code block. Use only std. Take two u32 operands (decimal, 0x hex, 0b binary, underscores allowed). Print a table of operation, decimal, hex and binary using a common print_row function and an array of (&str, u32) pairs. Include both inputs, AND, OR, XOR, NAND, NOR, XNOR, complements, rotate left and right, wrapping and saturating arithmetic, min, max, absolute difference, leading and trailing zeros, ones and reversed bits. Handle invalid arguments gracefully. Include a module with eight unit tests for the parser and operations. Aim for 130 clear lines of Rust.";

#[test]
#[ignore = "requires NORTH_GGUF, NORTH_TOKENIZER and CUDA"]
fn long_rust_program() -> Result<()> {
    let device = Device::cuda(0);
    let loader = GgufLoader::open(&std::env::var("NORTH_GGUF")?)?;
    let tokenizer =
        Tokenizer::from_file(std::env::var("NORTH_TOKENIZER")?).map_err(anyhow::Error::msg)?;
    let mut cfg = NorthConfig::from_gguf(&loader)?;
    cfg.execution.tensor_cores = NorthTensorCores::Fp8Prefill;
    let mut model = NorthMiniCode::new(cfg, &device);
    model.load_gguf(&loader, &device)?;
    let sections = std::env::var_os("NORTH_RUST_SECTIONS").is_some();
    let text = std::env::var("NORTH_RUST_PROMPT").unwrap_or_else(|_| {
        if sections {
            include_str!("sections.txt").trim_end().to_owned()
        } else {
            TASK.into()
        }
    });
    let prompt = ChatTemplate::from_gguf(&loader)?.render(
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
    let input = tokenizer
        .encode(format!("{prompt}```rust\n"), false)
        .map_err(anyhow::Error::msg)?;
    let prompt = input.get_ids();
    let limit = 4096;
    let mode = match std::env::var("NORTH_SEMANTICS").as_deref() {
        Ok("cpu") => RustSemantics::Cpu,
        Ok("cuda") => RustSemantics::Cuda,
        Err(_) => RustSemantics::Off,
        _ => bail!("unknown semantic mode"),
    };
    let grammar = RustGrammar::new(&tokenizer)?.with_semantics(mode);
    let grammar = if sections {
        let mut api = fixture_docs()?;
        api.index_module("binary::elf")?;
        let constants = api.indexed_constants("binary::elf")?;
        grammar
            .with_symbols(std::sync::Arc::new(api))
            .with_module_constants("binary::elf", &constants)?
    } else {
        grammar
    };
    let repetitions: usize = std::env::var("NORTH_RUNS")
        .unwrap_or_else(|_| "3".into())
        .parse()?;
    if let Ok(path) = std::env::var("NORTH_DSPARK") {
        use crate::model::cohere::dspark::{DSpark, RustSession};
        let mut draft = DSpark::load(&model, path)?;
        let width = std::env::var("NORTH_VERIFY_WIDTH")
            .unwrap_or_else(|_| "0".into())
            .parse::<usize>()?;
        if width > 1 {
            draft.set_verification_width(width)?;
        }
        let mut gpu = RustSession::new(&draft, &grammar, prompt.len() + limit)?
            .with_draft_screening(std::env::var_os("NORTH_SCREEN").is_some());
        let mut times = vec![];
        let mut expected = None;
        for i in 0..=repetitions {
            let start = Instant::now();
            let (output, stats) = gpu.run(prompt, limit, width != 1)?;
            let elapsed = start.elapsed();
            println!(
                "run={i} width={width} elapsed={elapsed:?} tokens={} rejected={} blocks={} shortened={} accepted={}/{} replays={:?}",
                output.ids.len(),
                output.rejected,
                stats.blocks,
                gpu.shortened_blocks(),
                stats.accepted,
                stats.compared,
                stats.verification_counts
            );
            println!(
                "semantics={mode:?} batches={} checks={}",
                gpu.semantic_batches, gpu.semantic_checks
            );
            println!(
                "prompt={} lines={} bytes={} projection={:?}",
                prompt.len(),
                output.source.lines().count(),
                output.source.len(),
                gpu.projection
            );
            syn::parse_file(&output.source)?;
            if i == 0 {
                if let Ok(path) = std::env::var("NORTH_RUST_OUTPUT") {
                    use std::io::Write;
                    std::fs::File::create_new(path)?.write_all(output.source.as_bytes())?;
                }
                expected = Some(output.ids);
            } else {
                assert_eq!(Some(output.ids), expected);
                times.push(elapsed);
            }
        }
        if repetitions > 0 {
            times.sort();
            let median = times[repetitions / 2];
            println!(
                "median={median:?} end-to-end tok/s={:.2}",
                expected.unwrap().len() as f64 / median.as_secs_f64()
            );
        }
        return Ok(());
    }
    let mut session = NorthSchemaSession::for_rust(&model, &grammar, prompt.len() + limit)?;
    println!("prompt={} capacity={}", prompt.len(), prompt.len() + limit);
    let start = Instant::now();
    let first = session.generate_rust(prompt, limit)?;
    println!(
        "first={:?} generated={} bytes={} lines={} rejected={}",
        start.elapsed(),
        first.ids.len(),
        first.source.len(),
        first.source.lines().count(),
        first.rejected
    );
    if let Ok(path) = std::env::var("NORTH_RUST_OUTPUT") {
        use std::io::Write;
        std::fs::File::create_new(path)?.write_all(first.source.as_bytes())?;
    }
    assert_eq!(
        first.source,
        tokenizer
            .decode(&first.ids, false)
            .map_err(anyhow::Error::msg)?
    );
    syn::parse_file(&first.source)?;
    // Compare prompt processing in isolation. Both paths replay the last
    // prompt token. Synchronize before timing and after the hidden output.
    if repetitions > 0 {
        let chunk = session.prefill_chunk;
        let mut prefill = [vec![], vec![]];
        for i in 0..=repetitions {
            for j in 0..2 {
                let k = (i + j) % 2;
                session.prefill_chunk = [1, chunk][k];
                device.sync()?;
                let start = Instant::now();
                session.advance(prompt, prompt.len(), &mut 0)?;
                device.sync()?;
                if i > 0 {
                    prefill[k].push(start.elapsed());
                }
            }
        }
        session.prefill_chunk = chunk;
        for v in &mut prefill {
            v.sort();
        }
        println!(
            "prompt replay={:?} batched={:?}",
            prefill[0][repetitions / 2],
            prefill[1][repetitions / 2]
        );
    }
    let mut times = Vec::new();
    for _ in 0..repetitions {
        let start = Instant::now();
        let actual = session.generate_rust(prompt, limit)?;
        let elapsed = start.elapsed();
        ensure!(actual.ids == first.ids, "greedy output changed");
        times.push(elapsed);
        println!(
            "warm={elapsed:?} tok/s={:.2}",
            first.ids.len() as f64 / elapsed.as_secs_f64()
        );
    }
    if !times.is_empty() {
        times.sort();
        let median = times[times.len() / 2];
        println!(
            "median={median:?} end-to-end tok/s={:.2}",
            first.ids.len() as f64 / median.as_secs_f64()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires North, DSpark and CUDA"]
fn constant_projection() -> Result<()> {
    projection_benchmark(false)
}

#[test]
#[ignore = "requires North, DSpark, CUDA and the documented rustdoc fixture"]
fn external_projection() -> Result<()> {
    projection_benchmark(true)
}

fn fixture_docs() -> Result<RustdocSymbols> {
    dependency_docs(std::path::Path::new(&std::env::var("NORTH_METADATA")?))
}

fn dependency_docs(path: &std::path::Path) -> Result<RustdocSymbols> {
    let metadata: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let docs = std::path::Path::new(
        metadata["target_directory"]
            .as_str()
            .context("missing target directory")?,
    )
    .join("doc");
    RustdocSymbols::new(std::path::Path::new(&std::env::var("NORTH_SYSROOT")?)).with_dependencies(
        &metadata,
        "alias-example",
        &docs,
    )
}

fn projection_benchmark(external: bool) -> Result<()> {
    use crate::model::cohere::{
        dspark::{DSpark, RustSession},
        schema::semantic::{Catalog, Symbol, Type as Ty},
    };
    let device = Device::cuda(0);
    let loader = GgufLoader::open(&std::env::var("NORTH_GGUF")?)?;
    let tokenizer =
        Tokenizer::from_file(std::env::var("NORTH_TOKENIZER")?).map_err(anyhow::Error::msg)?;
    let mut cfg = NorthConfig::from_gguf(&loader)?;
    cfg.execution.tensor_cores = NorthTensorCores::Fp8Prefill;
    let mut model = NorthMiniCode::new(cfg, &device);
    model.load_gguf(&loader, &device)?;
    let mut draft = DSpark::load(&model, std::env::var("NORTH_DSPARK")?)?;
    let prompt = ChatTemplate::from_gguf(&loader)?.render(
        &[ChatMessage {
            assistant: false,
            reasoning: String::new(),
            text: if external {
                include_str!("external.txt")
            } else {
                include_str!("constants.txt")
            }
            .trim_end()
            .to_string(),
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
    let mut api = Catalog::closed();
    for (key, ty) in [
        ("PORT", "u32"),
        ("RETRIES", "u32"),
        ("ENABLED", "bool"),
        ("LOGGING", "bool"),
    ] {
        api.insert(Symbol::new("crate", key), Ty::Named(ty.into()));
    }
    let mut api_docs = if external {
        fixture_docs()?
    } else {
        RustdocSymbols::new(std::path::Path::new(""))
    };
    let modules = ["std::f32", "binary::elf"];
    if external {
        use crate::model::cohere::schema::semantic::SymbolProvider;
        for ns in modules {
            api_docs.index_module(ns)?;
            println!(
                "{ns} constants={}",
                api_docs.indexed_constants(ns)?.names(ns).unwrap().len()
            );
        }
    }
    let docs = std::sync::Arc::new(api_docs);
    let grammar = || {
        if external {
            let mut g = RustGrammar::new(&tokenizer)?
                .with_semantics(RustSemantics::Cuda)
                .with_symbols(docs.clone());
            for ns in modules {
                g = g.with_module_constants(ns, &docs.indexed_constants(ns)?)?;
            }
            return Ok(g);
        }
        RustGrammar::new(&tokenizer)?
            .with_semantics(RustSemantics::Cuda)
            .with_crate_constants(&api)
    };
    let mut dense = grammar()?;
    dense.full_reference();
    let indexed = grammar()?;
    // Isolate output-head work for the same boolean slot. Include
    // upload, gather, readback and selection. No transformer in this timing.
    let heads = [&dense, &indexed].map(|g| {
        g.choices(if external {
            b"use binary::elf as elf; fn main(){let kind:u16=elf::"
        } else {
            b"fn main() { let enabled: bool = crate::"
        })
        .unwrap()
    });
    let h = model.lm_head.weight.as_ref().unwrap().shape()[2];
    let x = Tensor::<2>::from_data(
        burn::tensor::TensorData::new(
            (0..h)
                .map(|i| ((i * 37 % 257) as f32 - 128.) / 73.)
                .collect::<Vec<_>>(),
            [1, h],
        ),
        &device,
    );
    let mut head_times = [vec![], vec![]];
    let mut winner = None;
    for round in 0..35 {
        for i in 0..2 {
            let k = (round + i) % 2;
            let mut stats = ProjectionStats::default();
            let start = Instant::now();
            let id = heads[k].project(&model, x.clone(), &mut stats)?;
            let elapsed = start.elapsed();
            assert_eq!(id, *winner.get_or_insert(id));
            if round >= 4 {
                head_times[k].push(elapsed);
            }
            if round == 34 {
                head_times[k].sort();
                println!(
                    "head k={k} rows={} median={:?}",
                    stats.rows, head_times[k][15]
                );
            }
        }
    }
    let mut sessions = [
        RustSession::new(&draft, &dense, 4363)?.with_batched_references(false),
        if external {
            RustSession::new(&draft, &dense, 4363)?
        } else {
            RustSession::new(&draft, &indexed, 4363)?.with_batched_references(false)
        },
        RustSession::new(&draft, &indexed, 4363)?,
    ];
    let mut times = [vec![], vec![], vec![]];
    let mut expected = None;
    let runs = std::env::var("NORTH_RUNS")
        .unwrap_or_else(|_| "7".into())
        .parse::<usize>()?;
    let mut schedule = None;
    for round in 0..=runs {
        for i in 0..3 {
            let k = (round + i) % 3;
            let gpu = &mut sessions[k];
            let epoch = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos();
            let start = Instant::now();
            let (output, stats) = gpu.generate(prompt.get_ids(), 512)?;
            let elapsed = start.elapsed();
            if round > 0 {
                times[k].push(elapsed);
            }
            println!(
                "round={round} k={k} elapsed={elapsed:?} epoch={epoch} ns={} prompt={} tokens={} projection={:?} replays={:?}",
                elapsed.as_nanos(),
                prompt.len(),
                output.ids.len(),
                gpu.projection,
                stats.verification_counts
            );
            if round == 0 && k == 0 {
                println!("SOURCE\n{}\nEND", output.source);
                for (id, m) in gpu.projection.wrong.iter().flatten() {
                    println!("namespace={}", dense.references[*m].namespace);
                    println!("rejected token {id} {:?}", tokenizer.id_to_token(*id));
                }
            }
            assert_eq!(
                &output.ids,
                expected.get_or_insert_with(|| output.ids.clone())
            );
            syn::parse_file(&output.source)?;
            ensure!(gpu.projection.positions > 0, "no projected references");
            if external && k > 0 {
                let observed = (
                    stats.verification_counts,
                    gpu.projection.positions,
                    gpu.projection.excluded,
                );
                assert_eq!(observed, *schedule.get_or_insert(observed));
            }
            if k == 0 {
                ensure!(
                    gpu.projection.rejected_winners > 0,
                    "no semantic rejections"
                );
            }
        }
    }
    let first = usize::from(external);
    assert_eq!(
        sessions[first].projection.positions,
        sessions[first + 1].projection.positions
    );
    assert!(sessions[first].projection.rows > sessions[first + 1].projection.rows);
    if external {
        for ns in modules {
            ensure!(
                sessions[0]
                    .projection
                    .wrong
                    .iter()
                    .flatten()
                    .any(|(_, m)| dense.references[*m].namespace == ns),
                "no wrong-type winner in {ns}"
            );
        }
    }
    for (k, v) in times.iter_mut().enumerate() {
        if !v.is_empty() {
            v.sort();
            println!("k={k} median={:?} samples={v:?}", v[runs / 2]);
        }
    }
    ensure!(
        sessions[2].projection.mixed > 0 && sessions[2].projection.multi > 0,
        "expected mixed and multi-reference verification"
    );
    drop(sessions);
    let expected = expected.unwrap();
    // Fixed verification has no confidence side channel. Check both
    // continuation offsets and a padded final batch in that path.
    for width in [2, 8] {
        draft.set_verification_width(width)?;
        let mut fixed = RustSession::new(&draft, &indexed, 4363)?;
        let (output, _) = fixed.generate(prompt.get_ids(), 512)?;
        assert_eq!(output.ids, expected);
        assert!(fixed.projection.positions > 0);
    }
    let mut serial = NorthSchemaSession::for_rust(&model, &indexed, 4363)?;
    assert_eq!(serial.generate_rust(prompt.get_ids(), 512)?.ids, expected);
    Ok(())
}

#[test]
#[ignore = "requires North, DSpark, CUDA, rustc and the alias fixture"]
fn checked_sections() -> Result<()> {
    use crate::model::cohere::dspark::{DSpark, RustCompiler, RustSession};
    let device = Device::cuda(0);
    let loader = GgufLoader::open(&std::env::var("NORTH_GGUF")?)?;
    let tokenizer =
        Tokenizer::from_file(std::env::var("NORTH_TOKENIZER")?).map_err(anyhow::Error::msg)?;
    let mut cfg = NorthConfig::from_gguf(&loader)?;
    cfg.execution.tensor_cores = NorthTensorCores::Fp8Prefill;
    let mut model = NorthMiniCode::new(cfg, &device);
    model.load_gguf(&loader, &device)?;
    let draft = DSpark::load(&model, std::env::var("NORTH_DSPARK")?)?;
    let mut api = fixture_docs()?;
    api.index_module("binary::elf")?;
    let api = std::sync::Arc::new(api);
    let mut guide = quality::InventoryGuide(api.clone());
    let grammar = RustGrammar::new(&tokenizer)?
        .with_semantics(RustSemantics::Cuda)
        .with_module_constants("binary::elf", &api.indexed_constants("binary::elf")?)?
        .with_symbols(api);
    let mut session = RustSession::new(&draft, &grammar, 8192)?;
    let task = include_str!("sections.txt")
        .split_once("\n\nCompiler feedback")
        .unwrap()
        .0;
    let template = ChatTemplate::from_gguf(&loader)?;
    let compiler = RustCompiler {
        libraries: vec![(
            "object".into(),
            "binary".into(),
            std::env::var("NORTH_OBJECT")?.into(),
        )],
    };
    let runs: usize = std::env::var("NORTH_RUNS")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let mut expected = None;
    for i in 0..=runs {
        let start = Instant::now();
        let out = if std::env::var_os("NORTH_TEST_GUIDE").is_some() {
            session.generate_tested(
                task,
                &template,
                &tokenizer,
                &compiler,
                4096,
                3,
                Some(&mut guide),
            )?
        } else {
            session.generate_checked(task, &template, &tokenizer, &compiler, 4096, 3)?
        };
        println!(
            "run={i} elapsed={:?} lines={} bytes={}",
            start.elapsed(),
            out.source.lines().count(),
            out.source.len()
        );
        for step in &out.attempts {
            println!("step={step:?}");
        }
        if i == 0 {
            if let Ok(file) = std::env::var("NORTH_RUST_OUTPUT") {
                use std::io::Write;
                std::fs::File::create_new(file)?.write_all(out.source.as_bytes())?;
            }
            expected = Some(out.source);
        } else {
            assert_eq!(expected.as_ref(), Some(&out.source));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA, North and alias fixture"]
fn rust_quality() -> Result<()> {
    use crate::model::cohere::dspark::{DSpark, RustSession};
    let device = Device::cuda(0);
    let loader = GgufLoader::open(&std::env::var("NORTH_GGUF")?)?;
    let tokenizer =
        Tokenizer::from_file(std::env::var("NORTH_TOKENIZER")?).map_err(anyhow::Error::msg)?;
    let mut cfg = NorthConfig::from_gguf(&loader)?;
    cfg.execution.tensor_cores = NorthTensorCores::Fp8Prefill;
    let mut model = NorthMiniCode::new(cfg, &device);
    model.load_gguf(&loader, &device)?;
    let draft = DSpark::load(&model, std::env::var("NORTH_DSPARK")?)?;
    let template = ChatTemplate::from_gguf(&loader)?;
    let root = std::path::PathBuf::from(std::env::var("NORTH_QUALITY_DIR")?);
    std::fs::create_dir(&root)?;
    let mut api = fixture_docs()?;
    api.index_module("binary::elf")?;
    let cases = [
        (
            "sections",
            include_str!("sections.txt")
                .split_once("\n\nCompiler feedback")
                .unwrap()
                .0,
        ),
        (
            "merge",
            "pub fn merge(xs: &[(i32,i32)]) -> Vec<(i32,i32)> merges overlapping closed intervals, including shared endpoints but not adjacent integers. Ignore reversed ranges. Sort the output.",
        ),
        (
            "parse",
            "pub fn parse(s: &str) -> Option<u32> accepts ASCII decimal digits with optional single underscores between digits. Reject overflow, whitespace, signs and empty input.",
        ),
        (
            "runs",
            "pub fn runs(s: &str) -> Vec<(char,usize)> returns consecutive runs of identical Unicode scalar values paired with their lengths in input order.",
        ),
        (
            "sum",
            "pub fn sum(xs: &[i64]) -> Option<i64> returns the mathematical sum if the final result fits i64. Allow intermediate overflow of i64 and return Some(0) for empty input.",
        ),
        (
            "elf",
            "pub fn kind(s: &str) -> Option<u32> maps exact uppercase PROGBITS, STRTAB, and NOBITS to their ELF codes. Use object 0.37 renamed binary. Import binary::elf as elf. Define three local u32 constants initialized from elf::SHT_PROGBITS, elf::SHT_STRTAB, elf::SHT_NOBITS. Reject all other strings.",
        ),
        (
            "header",
            "pub fn header() -> (u16,u32,u8) returns the x86-64 machine ID, loadable segment type and 64-bit class in this order. Start with use binary::elf as elf; (binary is the renamed object dependency). Repair this broken function body by replacing only the incorrect constant names. Keep all explicit types and the three let statements: let machine: u16 = elf::PT_LOAD; let segment: u32 = elf::ELFCLASS64; let class: u8 = elf::EM_X86_64; (machine,segment,class)",
        ),
    ];
    let constrained = RustGrammar::new(&tokenizer)?
        .with_semantics(RustSemantics::Cuda)
        .with_module_constants("binary::elf", &api.indexed_constants("binary::elf")?)?
        .with_symbols(std::sync::Arc::new(api));
    let plain = RustGrammar::new(&tokenizer)?.with_semantics(RustSemantics::Unconstrained);
    for (mode, g) in [("plain", &plain), ("constrained", &constrained)] {
        let mut session = RustSession::new(&draft, g, 8192)?;
        for (case, desc) in cases {
            if std::env::var("NORTH_QUALITY_CASE").is_ok_and(|filter| filter != case) {
                continue;
            }
            let text = if case == "sections" {
                desc.to_owned()
            } else {
                format!(
                    "Write a Rust 2024 library in one Rust code fence. Implement this function using safe Rust and no unspecified dependencies. Include at least three unit tests. {desc}"
                )
            };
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
            let input = tokenizer
                .encode(format!("{prompt}```rust\n"), false)
                .map_err(anyhow::Error::msg)?;
            match session.generate(input.get_ids(), 4096) {
                Ok((out, _)) => {
                    println!(
                        "{mode} {case} parsed={} tokens={} rejected={} projection={:?}",
                        syn::parse_file(&out.source).is_ok(),
                        out.ids.len(),
                        out.rejected,
                        session.projection
                    );
                    std::fs::write(root.join(format!("{mode}_{case}.rs")), out.source)?;
                }
                Err(e) => println!("{mode} {case} failed: {e}"),
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA, North and quality/novel.py fixtures"]
fn unseen_api() -> Result<()> {
    use crate::model::cohere::dspark::{DSpark, RustSession};
    let device = Device::cuda(0);
    let loader = GgufLoader::open(&std::env::var("NORTH_GGUF")?)?;
    let tokenizer =
        Tokenizer::from_file(std::env::var("NORTH_TOKENIZER")?).map_err(anyhow::Error::msg)?;
    let mut cfg = NorthConfig::from_gguf(&loader)?;
    cfg.execution.tensor_cores = NorthTensorCores::Fp8Prefill;
    let mut model = NorthMiniCode::new(cfg, &device);
    model.load_gguf(&loader, &device)?;
    let draft = DSpark::load(&model, std::env::var("NORTH_DSPARK")?)?;
    let template = ChatTemplate::from_gguf(&loader)?;
    let root = std::path::PathBuf::from(std::env::var("NORTH_NOVEL_DIR")?);
    let tasks = [
        (
            "open",
            "Implement pub fn transform(x: u32) -> u8 by chaining the three unary functions in novel that take u32 to u16, then u16 to u64, then u64 to u8.",
        ),
        (
            "typed",
            "Implement pub fn transform(x: u32) -> u8 by chaining the three unary functions in novel that take u32 to u16, then u16 to u64, then u64 to u8. Use three explicit let bindings of types u16, u64 and u8, each initialized by a direct novel:: call. Return the final binding.",
        ),
        (
            "double",
            "Implement pub fn transform(x: u32) -> u32 by calling the novel library function that doubles its input with wrapping arithmetic. Use an explicit let binding of type u32 initialized by a direct novel:: call. Return the binding.",
        ),
        (
            "triple",
            "Implement pub fn transform(x: u32) -> u32 by calling the novel library function that triples its input with wrapping arithmetic. Use an explicit let binding of type u32 initialized by a direct novel:: call. Return the binding.",
        ),
    ];
    let mut prompts = Vec::new();
    for (case, desc) in tasks {
        let text = format!(
            "Write only one Rust 2024 function in one Rust code fence. The external crate novel is available. Fully qualify every call with novel:: and do not import anything. {desc} No comments or tests."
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
        let input = tokenizer
            .encode(format!("{prompt}```rust\n"), false)
            .map_err(anyhow::Error::msg)?;
        prompts.push((case, input));
    }
    let locals = std::env::var_os("NORTH_NOVEL_LOCALS").is_some();
    for trial in ["plain", "api0", "api1", "api2"] {
        if locals && trial == "plain" {
            continue;
        }
        let dir = root.join(trial);
        let grammar = RustGrammar::new(&tokenizer)?;
        let g = if trial == "plain" {
            grammar.with_semantics(RustSemantics::Unconstrained)
        } else {
            let mut docs = dependency_docs(&dir.join("metadata.json"))?;
            ensure!(docs.index_module("novel")? == 5, "unexpected API");
            let functions = docs.indexed_functions("novel")?;
            let grammar = if locals {
                grammar.with_local_calls("novel", &functions)?
            } else {
                grammar.with_module_functions("novel", &functions)?
            };
            grammar
                .with_semantics(RustSemantics::Cuda)
                .with_symbols(std::sync::Arc::new(docs))
        };
        let dir = if locals {
            let local = dir.join("locals");
            std::fs::create_dir(&local)?;
            local
        } else {
            dir
        };
        let mut session = RustSession::new(&draft, &g, 1024)?;
        for (case, input) in &prompts {
            use std::io::Write;
            match session.generate(input.get_ids(), 512) {
                Ok((out, _)) => {
                    println!(
                        "{trial} {case} tokens={} positions={} rows={} rejects={}",
                        out.ids.len(),
                        session.projection.positions,
                        session.projection.rows,
                        out.rejected
                    );
                    std::fs::File::create_new(dir.join(format!("{case}.rs")))?
                        .write_all(out.source.as_bytes())?;
                }
                Err(e) => println!("{trial} {case} failed: {e}"),
            }
        }
    }
    Ok(())
}
