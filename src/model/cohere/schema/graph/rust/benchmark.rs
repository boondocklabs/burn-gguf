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
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(std::env::var("NORTH_METADATA")?)?)?;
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
    let grammar = RustGrammar::new(&tokenizer)?
        .with_semantics(RustSemantics::Cuda)
        .with_module_constants("binary::elf", &api.indexed_constants("binary::elf")?)?
        .with_symbols(std::sync::Arc::new(api));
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
        let out = session.generate_checked(task, &template, &tokenizer, &compiler, 4096, 3)?;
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
