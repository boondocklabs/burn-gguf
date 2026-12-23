use super::*;
use crate::{GgufLoader, model::cohere::NorthConfig};
use std::time::Instant;

#[derive(Facet)]
#[repr(u8)]
#[allow(dead_code)]
enum Action {
    Accept,
    Reject,
}

#[derive(Facet)]
struct Decision {
    ok: bool,
    count: u32,
    action: Action,
}

#[derive(Facet)]
struct Record {
    decision: Decision,
    text: String,
    score: u8,
}

#[test]
fn canonical_json() -> Result<()> {
    let re = regex::Regex::new(&format!(r"\A{}\z", pattern(Record::SHAPE)?))?;
    let json = r#"{"decision":{"ok":true,"count":4294967295,"action":"Reject"},"text":"a \"test\"!","score":255}"#;
    assert!(re.is_match(json));
    for invalid in [
        json.replace("255", "256"),
        json.replace("4294967295", "4294967296"),
        json.replace("true", "null"),
        json.replace("Reject", "Other"),
        json.replace("255", "01"),
    ] {
        assert!(!re.is_match(&invalid));
    }
    assert!(pattern(Vec::<bool>::SHAPE).is_err());
    Ok(())
}

fn after<'a>(schema: &'a NorthSchema, tokenizer: &Tokenizer, prefix: &str) -> Result<&'a State> {
    let mut state = &schema.states[0];
    for id in tokenizer
        .encode(prefix, false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
    {
        let edge = state
            .ids
            .binary_search(id)
            .map_err(|_| anyhow::anyhow!("invalid {id} in {prefix}"))?;
        state = &schema.states[state.next[edge]];
    }
    Ok(state)
}

fn benchmark_device() -> Device {
    #[cfg(feature = "metal")]
    let device = Device::metal();
    #[cfg(all(not(feature = "metal"), feature = "cuda"))]
    let device = Device::cuda(0);
    #[cfg(not(any(feature = "metal", feature = "cuda")))]
    let device = Device::default();
    device
}

#[test]
#[ignore = "requires NORTH_GGUF, NORTH_TOKENIZER and a GPU"]
fn projection_benchmark() -> Result<()> {
    let device = benchmark_device();
    let loader = GgufLoader::open(&std::env::var("NORTH_GGUF")?)?;
    let tokenizer =
        Tokenizer::from_file(std::env::var("NORTH_TOKENIZER")?).map_err(anyhow::Error::msg)?;
    // Load the real tied head and final norm without allocating transformer layers.
    let mut cfg = NorthConfig::from_gguf(&loader)?;
    let full_model = std::env::var_os("NORTH_FULL_MODEL").is_some();
    if std::env::var_os("NORTH_FP8_PREFILL").is_some() {
        cfg.execution.tensor_cores = crate::model::cohere::NorthTensorCores::Fp8Prefill;
    }
    println!("prefill={:?}", cfg.execution.tensor_cores);
    if !full_model {
        cfg.num_layers = 0;
    }
    let mut model = NorthMiniCode::new(cfg, &device);
    model.load_gguf(&loader, &device)?;
    let head = model.lm_head.weight.as_ref().unwrap();
    let [_, vocab, h] = head.shape();
    let x = Tensor::<2>::from_data(
        burn::tensor::TensorData::new(
            (0..h)
                .map(|i| ((i * 37 % 257) as f32 - 128.) / 73.)
                .collect::<Vec<_>>(),
            [1, h],
        ),
        &device,
    );
    let start = Instant::now();
    let plan = NorthSchema::compile::<Record>(&tokenizer, &device)?;
    device.sync()?;
    println!(
        "vocab={vocab} hidden={h} states={} compile={:?}",
        plan.states.len(),
        start.elapsed()
    );
    let cases = [
        ("bool", r#"{"decision":{"ok":"#),
        ("u32", r#"{"decision":{"ok":true,"count":"#),
        (
            "string",
            r#"{"decision":{"ok":true,"count":10,"action":"Accept"},"text":""#,
        ),
    ];
    let dense = || head.matmul(x.clone(), 0);
    let reference = dense().try_to_data()?.try_to_vec::<f32>()?;
    for (label, prefix) in cases {
        let state = after(&plan, &tokenizer, prefix)?;
        let rows = state.rows.as_ref().context("expected multiple choices")?;
        let indexed = || head.vocabulary_rows(x.clone(), rows.clone());
        let scores = indexed().try_to_data()?.try_to_vec::<f32>()?;
        assert_eq!(scores.len(), state.ids.len());
        let mut error = 0f32;
        for (&id, &score) in state.ids.iter().zip(&scores) {
            let expected = reference[id as usize];
            let diff = (score - expected).abs();
            assert!(
                diff <= 1e-4 * (1. + expected.abs()),
                "id={id}: {score} vs {expected}"
            );
            error = error.max(diff);
        }
        // Alternate order, synchronize each invocation, exclude shader warmup.
        for read in [false, true] {
            let measure = |y: &dyn Fn() -> Tensor<2>| -> Result<f64> {
                let start = Instant::now();
                let logits = y();
                if read {
                    std::hint::black_box(logits.try_to_data()?.try_to_vec::<f32>()?);
                } else {
                    device.sync()?;
                    std::hint::black_box(logits);
                }
                Ok(start.elapsed().as_secs_f64() * 1e6)
            };
            let mut full = vec![];
            let mut sparse = vec![];
            for i in 0..35 {
                if i % 2 == 0 {
                    full.push(measure(&dense)?);
                    sparse.push(measure(&indexed)?);
                } else {
                    sparse.push(measure(&indexed)?);
                    full.push(measure(&dense)?);
                }
            }
            let median = |v: &mut Vec<f64>| {
                v.drain(..4);
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let a = median(&mut full);
            let b = median(&mut sparse);
            println!(
                "{label} k={} readback={read} full={a:.1}us indexed={b:.1}us ratio={:.2}x max_error={error}",
                state.ids.len(),
                a / b
            );
        }
    }
    let schema = NorthSchema::compile::<Decision>(&tokenizer, &device)?;
    let mut sampler = Sampler::new(
        crate::sampling::Options {
            temperature: 0.,
            ..Default::default()
        },
        &[],
    )?;
    let ids = compare_generation(&model, &[2], &schema, &mut sampler, full_model)?;
    let json = tokenizer.decode(&ids, false).map_err(anyhow::Error::msg)?;
    println!("full_model={full_model} greedy parity: {json}");
    assert!(regex::Regex::new(&format!(r"\A{}\z", pattern(Decision::SHAPE)?))?.is_match(&json));
    if full_model {
        rust_source::generate_rust(&model, &loader, &tokenizer, &device)?;
    }
    Ok(())
}

fn compare_generation(
    model: &NorthMiniCode,
    prompt: &[u32],
    schema: &NorthSchema,
    sampler: &mut Sampler,
    full_model: bool,
) -> Result<Vec<u32>> {
    let head = model.lm_head.weight.as_ref().unwrap();
    // Both paths use identical constraint transitions, forced runs and greedy
    // sampling. The dense control gathers legal scores only after projection.
    let mut run = |indexed: bool| -> Result<_> {
        sampler.reset();
        let start = Instant::now();
        let ids = if indexed {
            model.generate_schema(prompt, schema, sampler, &mut rand::rng(), 96)?
        } else {
            model.generate_with_projection(
                prompt,
                schema,
                sampler,
                &mut rand::rng(),
                96,
                |x, rows| Ok(head.matmul(x, 0).select(1, rows.flatten(0, 1))),
            )?
        };
        Ok((ids, start.elapsed()))
    };
    let (ids, _) = run(true)?;
    assert_eq!(ids, run(false)?.0);
    if full_model {
        let mut times = [vec![], vec![]];
        for i in 0..7 {
            for j in 0..2 {
                let k = (i + j) % 2;
                let (actual, elapsed) = run(k == 1)?;
                assert_eq!(ids, actual);
                times[k].push(elapsed);
            }
        }
        for samples in &mut times {
            samples.sort();
        }
        println!(
            "{} tokens, full head {:?}, indexed {:?}",
            ids.len(),
            times[0][3],
            times[1][3]
        );
    }
    #[cfg(feature = "cuda")]
    if full_model && crate::target::Target::of(&schema.device) == crate::target::Target::Cuda {
        compare_graphs(model, schema, prompt, sampler, &ids)?;
    }
    Ok(ids)
}

mod rust_source;

#[cfg(feature = "cuda")]
fn compare_graphs(
    model: &NorthMiniCode,
    schema: &NorthSchema,
    prompt: &[u32],
    sampler: &mut Sampler,
    expected: &[u32],
) -> Result<()> {
    // Include every prompt token in every timed request. All paths
    // start at position zero and consume every prompt and forced token.
    let mut sessions = Vec::new();
    let chunk = model
        .prefill_chunk_size(prompt.len() + 96)
        .min(prompt.len() + 96);
    for (dense, batch) in [(false, chunk), (true, chunk), (false, 1)] {
        let start = Instant::now();
        let session = NorthSchemaSession::new(model, schema, prompt.len() + 96)?;
        let default_batch =
            if model.execution.tensor_cores == crate::model::cohere::NorthTensorCores::Off {
                1
            } else {
                chunk
            };
        let mut session = if batch == default_batch {
            session
        } else {
            session.with_prefill_chunk(batch)
        };
        let setup = start.elapsed();
        session.dense = dense;
        sampler.reset();
        let first = Instant::now();
        let ids = session.generate(prompt, sampler, &mut rand::rng(), 96)?;
        println!(
            "graph dense={dense} chunk={batch} prompt={} setup={setup:?} first={:?} heads={}",
            prompt.len(),
            first.elapsed(),
            session.captured_heads()
        );
        assert_eq!(ids, expected, "graph/eager mismatch");
        assert!(session.captured_heads() > 0);
        sessions.push(session);
    }
    let mut times = [vec![], vec![], vec![]];
    for i in 0..8 {
        for j in 0..3 {
            let k = (i + j) % 3;
            let session = &mut sessions[k];
            let heads = session.captured_heads();
            sampler.reset();
            let start = Instant::now();
            let ids = session.generate(prompt, sampler, &mut rand::rng(), 96)?;
            let elapsed = start.elapsed();
            assert_eq!(ids, expected);
            assert_eq!(session.captured_heads(), heads);
            if i > 0 {
                times[k].push(elapsed);
            }
        }
    }
    for t in &mut times {
        t.sort();
    }
    println!(
        "batched full {:?}, batched indexed {:?}, token replay indexed {:?}, prefill speedup {:.3}x",
        times[1][3],
        times[0][3],
        times[2][3],
        times[2][3].as_secs_f64() / times[0][3].as_secs_f64()
    );
    Ok(())
}
