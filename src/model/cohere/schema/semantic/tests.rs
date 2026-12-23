use super::*;
use Op::*;

fn name(s: &str) -> Symbol {
    Symbol::new("value", s)
}
fn int() -> Type {
    Type::Named("Int".into())
}
fn boolean() -> Type {
    Type::Named("Bool".into())
}

fn paths(dag: &BoundDag) -> Vec<Vec<u32>> {
    fn visit(nodes: &[Edges], i: usize, path: &mut Vec<u32>, out: &mut Vec<Vec<u32>>) {
        if nodes[i].is_empty() {
            out.push(path.clone());
        }
        for &(id, next) in &nodes[i] {
            path.push(id);
            visit(nodes, next, path, out);
            path.pop();
        }
    }
    let mut out = vec![];
    visit(dag.nodes(), 0, &mut vec![], &mut out);
    out
}

#[test]
fn diamond_and_shared_token_prefix() -> Result<()> {
    let mut b = Builder::default();
    b.fragment(&[1], [EnterScope, Expect(int())])?;
    b.choice(
        ["x", "y"]
            .into_iter()
            .enumerate()
            .map(|(i, key)| (vec![2, 3 + i as u32], vec![Push(int()), Bind(name(key))])),
    )?;
    b.choice(["x", "y"].into_iter().enumerate().map(|(i, key)| {
        (
            vec![5 + i as u32],
            vec![Resolve(name(key)), Check, EndExpect, LeaveScope],
        )
    }))?;
    let program = b.build()?;
    let dag = program.bind(&Catalog::closed(), Budget::default())?;
    assert_eq!(paths(&dag), [vec![1, 2, 3, 5], vec![1, 2, 4, 6]]);
    assert_eq!(
        paths(&program.bind(&Catalog::default(), Budget::default())?).len(),
        4
    );
    for budget in [
        Budget {
            states: 2,
            trials: 100,
        },
        Budget {
            states: 100,
            trials: 1,
        },
    ] {
        assert!(program.bind(&Catalog::default(), budget).is_err());
    }
    Ok(())
}

#[test]
fn shadowing_prunes_prior_edges_and_restores_outer_type() -> Result<()> {
    let mut external = Catalog::closed();
    external.insert(name("x"), int());
    let mut b = Builder::default();
    b.choice([
        (vec![1], vec![EnterScope, Push(boolean()), Bind(name("x"))]),
        (vec![2], vec![EnterScope]),
    ])?;
    b.fragment(
        &[3],
        [
            Expect(boolean()),
            Resolve(name("x")),
            Check,
            EndExpect,
            LeaveScope,
        ],
    )?;
    b.fragment(&[4], [Expect(int()), Resolve(name("x")), Check, EndExpect])?;
    let program = b.build()?;
    assert_eq!(
        paths(&program.bind(&external, Budget::default())?),
        [vec![1, 3, 4]]
    );
    external.insert(name("x"), boolean());
    assert!(program.bind(&external, Budget::default()).is_err());
    Ok(())
}

#[test]
fn provider_calls_and_members() -> Result<()> {
    struct Api;
    impl SymbolProvider for Api {
        fn lookup(&self, key: &Symbol) -> Lookup {
            if key == &name("p") {
                Lookup::Found(Type::Named("Point".into()))
            } else if key == &Symbol::member("Point", "test") {
                Lookup::Found(Type::Function {
                    params: vec![int()],
                    result: Box::new(boolean()),
                })
            } else {
                Lookup::Missing
            }
        }
    }
    let mut b = Builder::default();
    b.fragment(
        &[1],
        [
            Expect(boolean()),
            Resolve(name("p")),
            Member("test".into()),
            BeginCall,
        ],
    )?;
    b.choice([
        (vec![2], vec![Push(int()), Argument]),
        (vec![3], vec![Push(boolean()), Argument]),
        (vec![4], vec![]),
        (vec![5], vec![Push(int()), Argument, Push(int()), Argument]),
    ])?;
    b.fragment(&[6], [EndCall, Check, EndExpect])?;
    assert_eq!(
        paths(&b.build()?.bind(&Api, Budget::default())?),
        [vec![1, 2, 6]]
    );
    Ok(())
}

#[test]
fn invalid_programs() {
    for ops in [
        vec![LeaveScope],
        vec![EnterScope],
        vec![Push(int()), Bind(name("x"))],
        vec![Check],
        vec![Argument],
        vec![EndCall],
    ] {
        assert!(SemanticDag::new(vec![vec![Edge::new(1, 1, ops)], vec![]]).is_err());
    }
    assert!(
        SemanticDag::new(vec![
            vec![Edge::new(1, 1, [EnterScope]), Edge::new(2, 1, [])],
            vec![]
        ])
        .is_err()
    );
    assert!(SemanticDag::new(vec![vec![Edge::new(1, 0, [])]]).is_err());
    let mut b = Builder::default();
    assert!(b.choice([(vec![1], vec![]), (vec![1, 2], vec![])]).is_err());
    assert!(b.choice([(vec![1, 2], vec![]), (vec![1], vec![])]).is_err());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires North GGUF, tokenizer and CUDA"]
fn semantic_benchmark() -> Result<()> {
    use crate::{
        GgufLoader,
        model::cohere::{
            NorthConfig, NorthMiniCode, NorthTensorCores,
            schema::{DagSession, NorthSchemaSession},
        },
        sampling::{Options, Sampler},
    };
    use std::time::Instant;
    let device = Device::cuda(0);
    let loader = GgufLoader::open(&std::env::var("NORTH_GGUF")?)?;
    let tokenizer = tokenizers::Tokenizer::from_file(std::env::var("NORTH_TOKENIZER")?)
        .map_err(anyhow::Error::msg)?;
    let encode = |s: &str| -> Result<Vec<u32>> {
        Ok(tokenizer
            .encode(s, false)
            .map_err(anyhow::Error::msg)?
            .get_ids()
            .to_vec())
    };
    let prompt = encode(
        "Write a Rust function using wrapping addition and a conditional. Return only source code.\n",
    )?;
    let mut external = Catalog::closed();
    for key in ["a", "b"] {
        external.insert(name(key), int());
    }
    for key in ["c", "d"] {
        external.insert(name(key), boolean());
    }
    let mut b = Builder::default();
    b.fragment(
        &encode("fn combine(a: i32, b: i32, c: bool, d: bool) -> i32 {\n    let ")?,
        [EnterScope],
    )?;
    b.choice(["x", "y"].map(|key| (encode(key).unwrap(), vec![Push(int()), Bind(name(key))])))?;
    b.fragment(&encode(" = a;\n    if ")?, [Expect(boolean())])?;
    let refs = || {
        (b'a'..=b'z').map(|ch| {
            let key = char::from(ch).to_string();
            (encode(&key).unwrap(), vec![Resolve(name(&key)), Check])
        })
    };
    b.choice(refs())?;
    b.fragment(&encode(" {\n        ")?, [EndExpect, Expect(int())])?;
    for arm in 0..2 {
        b.choice(refs())?;
        for _ in 0..5 {
            b.fragment(&encode(".wrapping_add(")?, [])?;
            b.choice(refs())?;
            b.fragment(&encode(")")?, [])?;
        }
        if arm == 0 {
            b.fragment(&encode("\n    } else {\n        ")?, [])?;
        }
    }
    b.fragment(&encode("\n    }\n}\n")?, [EndExpect, LeaveScope])?;
    let program = b.build()?;
    let mut times = vec![];
    for _ in 0..101 {
        let start = Instant::now();
        std::hint::black_box(program.bind(&external, Budget::default())?);
        times.push(start.elapsed());
    }
    times.sort();
    let bound = program.bind(&external, Budget::default())?;
    let dag = bound.to_syntax_dag(&device)?;
    let schema = bound.to_schema(&device)?;
    println!(
        "bind={:?} nodes={} states={} trials={} compact={} width={} tokens={} prompt={}",
        times[50],
        program.nodes.len(),
        bound.states_examined,
        bound.edges_examined,
        bound.nodes.len(),
        dag.max_choices(),
        dag.max_tokens(),
        prompt.len()
    );
    let mut cfg = NorthConfig::from_gguf(&loader)?;
    cfg.execution.tensor_cores = NorthTensorCores::Fp8Prefill;
    let mut model = NorthMiniCode::new(cfg, &device);
    model.load_gguf(&loader, &device)?;
    let mut dense = NorthSchemaSession::new(&model, &schema, 512)?;
    dense.dense = true;
    let mut indexed = NorthSchemaSession::new(&model, &schema, 512)?;
    let mut replay = DagSession::new(&model, &dag, 512)?;
    let mut sampler = Sampler::new(
        Options {
            temperature: 0.,
            repeat_penalty: 1.,
            ..Default::default()
        },
        &[],
    )?;
    let mut samples = [vec![], vec![], vec![]];
    let mut reference = None;
    for round in 0..=15 {
        for i in 0..3 {
            let k = (round + i) % 3;
            sampler.reset();
            let start = Instant::now();
            let ids = match k {
                0 => dense.generate(&prompt, &mut sampler, &mut rand::rng(), 256)?,
                1 => indexed.generate(&prompt, &mut sampler, &mut rand::rng(), 256)?,
                _ => replay.generate(&prompt, 256)?,
            };
            let elapsed = start.elapsed();
            if round > 0 {
                samples[k].push(elapsed);
            }
            assert_eq!(
                &ids,
                reference.get_or_insert_with(|| ids.clone()),
                "mode {k}"
            );
        }
    }
    for (label, times) in ["full", "indexed", "dag"].iter().zip(&mut samples) {
        times.sort();
        println!(
            "{label} median={:?} range={:?}..{:?}",
            times[7], times[0], times[14]
        );
    }
    let source = tokenizer
        .decode(&reference.unwrap(), false)
        .map_err(anyhow::Error::msg)?;
    syn::parse_file(&source)?;
    println!("SOURCE\n{source}END");
    Ok(())
}

#[test]
fn provider_order_and_exhaustiveness() -> Result<()> {
    let mut inner = Catalog::closed();
    inner.insert(name("x"), boolean());
    let mut outer = Catalog::closed();
    outer.insert(name("x"), int());
    outer.insert(name("y"), int());
    let providers = Providers(&[&inner, &outer]);
    let incomplete = Catalog::default();
    let partial = Providers(&[&incomplete, &outer]);
    assert_eq!(partial.lookup(&name("x")), Lookup::Unknown);
    let mut b = Builder::default();
    b.fragment(&[1], [Expect(int())])?;
    let encode = |s: &str| Ok(vec![s.as_bytes()[0] as u32]);
    assert!(b.reference(&partial, "value", &[], encode).is_err());
    b.reference(&providers, "value", &[], encode)?;
    b.fragment(&[2], [EndExpect])?;
    let program = b.build()?;
    assert_eq!(
        paths(&program.bind(&providers, Budget::default())?),
        [vec![1, b'y' as u32, 2]]
    );
    Ok(())
}

#[test]
#[ignore = "CPU provider scaling benchmark"]
fn provider_benchmark() -> Result<()> {
    use std::time::Instant;
    for size in [64, 1024, 8192] {
        let mut catalog = Catalog::closed();
        for i in 0..size {
            catalog.insert(
                name(&format!("v{i:04}")),
                if i % 8 == 0 { int() } else { boolean() },
            );
        }
        let mut b = Builder::default();
        b.fragment(&[1], [Expect(int())])?;
        let start = Instant::now();
        b.reference(&catalog, "value", &[], |s| {
            Ok(s.bytes().map(u32::from).collect())
        })?;
        b.fragment(&[2], [EndExpect])?;
        let program = b.build()?;
        let build = start.elapsed();
        let mut times = vec![];
        for _ in 0..21 {
            let start = Instant::now();
            let bound = program.bind(&catalog, Budget::default())?;
            times.push(start.elapsed());
            assert_eq!(paths(&bound).len(), size / 8);
        }
        times.sort();
        println!(
            "symbols={size} legal={} build={build:?} bind={:?}",
            size / 8,
            times[10]
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn device_stack_parity() -> Result<()> {
    let device = Device::cuda(0);
    let mut api = Catalog::closed();
    api.insert(name("x"), int());
    api.insert(
        Symbol::member("Int", "test"),
        Type::Function {
            params: vec![int()],
            result: Box::new(boolean()),
        },
    );
    let mut gpu = DeviceStack::new(&device, 4)?;
    let mut cpu = Env::default();
    for (ops, ok) in [
        (vec![EnterScope, Resolve(name("x")), Bind(name("y"))], true),
        (vec![EnterScope, Push(boolean()), Bind(name("x"))], true),
        (
            vec![
                LeaveScope,
                Resolve(name("x")),
                Expect(boolean()),
                Check,
                EndExpect,
            ],
            false,
        ),
        (
            vec![
                Resolve(name("x")),
                Expect(boolean()),
                Check,
                EndExpect,
                LeaveScope,
            ],
            true,
        ),
        (
            vec![Resolve(name("y")), Member("test".into()), BeginCall],
            true,
        ),
        (vec![EndCall], false),
        (vec![Push(boolean()), Argument], false),
        (
            vec![
                Push(int()),
                Argument,
                EndCall,
                Expect(boolean()),
                Check,
                EndExpect,
            ],
            true,
        ),
        (
            vec![
                Push(Type::Named("String".into())),
                Require(TraitBound::Copy),
            ],
            false,
        ),
        (
            vec![Push(Type::Named("f64".into())), Require(TraitBound::Eq)],
            false,
        ),
        (
            vec![
                Push(Type::Named("String".into())),
                Push(Type::Named("&String".into())),
                Compare,
            ],
            false,
        ),
        (
            vec![
                Push(Type::Named("&String".into())),
                Require(TraitBound::Copy),
                Expect(Type::Named("&str".into())),
                Check,
                EndExpect,
            ],
            true,
        ),
        (vec![Resolve(name("absent"))], false),
        (vec![LeaveScope], true),
    ] {
        let mut trial = cpu.clone();
        assert_eq!(trial.apply_all(&ops, &api), ok);
        assert_eq!(gpu.apply(&ops, &api)?, ok, "{ops:?}");
        if ok {
            cpu = trial;
        }
    }
    assert!(gpu.balanced());
    assert!(gpu.apply(&vec![EnterScope; 5], &api).is_err());
    assert!(gpu.balanced());
    assert!(gpu.apply(&[LeaveScope], &api).is_err());
    Ok(())
}
