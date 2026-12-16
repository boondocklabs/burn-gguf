// GGUF LoRA training with pluggable supervised and RLVR strategies.
use anyhow::{Context, Result, bail, ensure};
use burn_gguf::burn::{
    data::dataloader::Progress,
    train::{
        Interrupter,
        metric::{
            LossInput, LossMetric, Metric, MetricDefinition, MetricId, MetricMetadata, Numeric,
        },
        renderer::{MetricState, default_renderer},
    },
};
use burn_gguf::{
    GgufLoader, LoraConfig,
    burn::tensor::Device,
    load_lora_model,
    model::strategy::{RewardVerifier, Rlvr, Supervised, TrainingSample, TrainingStrategy},
};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
};
use tokenizers::Tokenizer;

#[derive(Debug)]
struct Options {
    strategy: StrategyKind,
    model: PathBuf,
    tokenizer: PathBuf,
    data: PathBuf,
    output: PathBuf,
    resume: Option<PathBuf>,
    rank: usize,
    last_blocks: usize,
    seed: u64,
    steps: Option<usize>,
    save_every: Option<usize>,
    profile_steps: bool,
    inspect_data: bool,
    max_seq_len: usize,
    learning_rate: f64,
    max_gradient_norm: f64,
    cuda_index: usize,
    eval_only: bool,
    group_size: usize,
    max_new_tokens: usize,
    temperature: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StrategyKind {
    Supervised,
    Rlvr,
}

impl Options {
    fn parse() -> Result<Self> {
        let mut model = None;
        let mut tokenizer = None;
        let mut data = None;
        let mut output = None;
        let mut resume = None;
        let mut rank = 8;
        let mut last_blocks = 2;
        let mut seed = 42;
        let mut steps = None;
        let mut save_every = None;
        let mut profile_steps = false;
        let mut inspect_data = false;
        let mut max_seq_len = 128;
        let mut learning_rate = 1e-3;
        let mut max_gradient_norm = 1.;
        let mut cuda_index = 0;
        let mut eval_only = false;
        let mut strategy = StrategyKind::Supervised;
        let mut group_size = 4;
        let mut max_new_tokens = 32;
        let mut temperature = 1.0;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            if matches!(arg.as_str(), "--help" | "-h") {
                println!(
                    "gguf-train --model MODEL.gguf --tokenizer tokenizer.json --data examples.jsonl --output RUN_DIR [--strategy supervised|rlvr] [--steps N] [--save-every N] [--profile-steps] [--inspect-data] [--rank N] [--last-blocks N] [--learning-rate RATE] [--max-gradient-norm N] [--max-seq-len N] [--seed N] [--cuda-index N] [--resume adapter.gguf] [--eval-only] [--group-size N] [--max-new-tokens N] [--temperature T]\n\nSupervised rows need prompt and completion strings. RLVR rows need prompt and answer strings. RLVR samples a group of completions and uses exact trimmed answer equality as its verifier. --eval-only requires --resume."
                );
                std::process::exit(0);
            }
            if arg == "--eval-only" {
                eval_only = true;
                continue;
            }
            if arg == "--profile-steps" {
                profile_steps = true;
                continue;
            }
            if arg == "--inspect-data" {
                inspect_data = true;
                continue;
            }
            let value = args
                .next()
                .with_context(|| format!("missing value for {arg}"))?;
            match arg.as_str() {
                "--model" => model = Some(value.into()),
                "--tokenizer" => tokenizer = Some(value.into()),
                "--data" => data = Some(value.into()),
                "--output" => output = Some(value.into()),
                "--resume" => resume = Some(value.into()),
                "--rank" => rank = value.parse()?,
                "--last-blocks" => last_blocks = value.parse()?,
                "--seed" => seed = value.parse()?,
                "--steps" => steps = Some(value.parse()?),
                "--save-every" => save_every = Some(value.parse()?),
                "--max-seq-len" => max_seq_len = value.parse()?,
                "--learning-rate" => learning_rate = value.parse()?,
                "--max-gradient-norm" => max_gradient_norm = value.parse()?,
                "--cuda-index" => cuda_index = value.parse()?,
                "--strategy" => {
                    strategy = match value.as_str() {
                        "supervised" => StrategyKind::Supervised,
                        "rlvr" => StrategyKind::Rlvr,
                        _ => bail!("unknown strategy {value}; expected supervised or rlvr"),
                    }
                }
                "--group-size" => group_size = value.parse()?,
                "--max-new-tokens" => max_new_tokens = value.parse()?,
                "--temperature" => temperature = value.parse()?,
                _ => bail!("unknown argument {arg}"),
            }
        }
        let options = Self {
            strategy,
            model: model.context("--model is required")?,
            tokenizer: tokenizer.context("--tokenizer is required")?,
            data: data.context("--data is required")?,
            output: output.context("--output is required")?,
            resume,
            rank,
            last_blocks,
            seed,
            steps,
            save_every,
            profile_steps,
            inspect_data,
            max_seq_len,
            learning_rate,
            max_gradient_norm,
            cuda_index,
            eval_only,
            group_size,
            max_new_tokens,
            temperature,
        };
        ensure!(
            options.rank > 0 && options.last_blocks > 0 && options.max_seq_len >= 2,
            "rank and last-blocks must be positive; max-seq-len must be at least 2"
        );
        ensure!(
            options.steps.is_none_or(|n| n > 0),
            "steps must be positive"
        );
        ensure!(
            options.save_every.is_none_or(|n| n > 0),
            "save-every must be positive"
        );
        ensure!(
            options.learning_rate.is_finite()
                && options.learning_rate > 0.
                && options.max_gradient_norm.is_finite()
                && options.max_gradient_norm > 0.,
            "invalid optimizer settings"
        );
        ensure!(
            !options.eval_only || options.resume.is_some(),
            "--eval-only requires --resume adapter.gguf"
        );
        if options.strategy == StrategyKind::Rlvr {
            ensure!(options.group_size >= 2, "group-size must be at least 2");
            ensure!(
                options.max_new_tokens > 0 && options.max_new_tokens < options.max_seq_len,
                "max-new-tokens must be positive and below max-seq-len"
            );
            ensure!(
                options.temperature.is_finite() && options.temperature > 0.,
                "temperature must be finite and positive"
            );
        }
        Ok(options)
    }
}

fn read_samples(
    path: &Path,
    tokenizer: &Tokenizer,
    vocab: usize,
    max_seq_len: usize,
    strategy: StrategyKind,
    max_new_tokens: usize,
) -> Result<Vec<TrainingSample>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut samples = Vec::new();
    for (line_number, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: serde_json::Value = serde_json::from_str(&line)
            .with_context(|| format!("invalid JSON at line {}", line_number + 1))?;
        let id = row
            .get("task_id")
            .or_else(|| row.get("id"))
            .and_then(|v| v.as_str())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("line-{}", line_number + 1));
        let prompt = row
            .get("prompt")
            .and_then(|v| v.as_str())
            .with_context(|| format!("line {} needs a prompt string", line_number + 1))?;
        ensure!(
            !prompt.is_empty(),
            "line {} has an empty prompt",
            line_number + 1
        );
        let prompt_ids = tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("tokenize prompt at line {}: {e}", line_number + 1))?
            .get_ids()
            .to_vec();
        let prompt_len = prompt_ids.len();
        let mut ids = prompt_ids;
        let answer = if strategy == StrategyKind::Rlvr {
            let answer = row
                .get("answer")
                .and_then(|v| v.as_str())
                .with_context(|| format!("line {} needs an answer string", line_number + 1))?;
            ensure!(
                !answer.trim().is_empty(),
                "line {} has an empty answer",
                line_number + 1
            );
            Some(answer.to_owned())
        } else {
            let completion = row
                .get("completion")
                .and_then(|v| v.as_str())
                .with_context(|| format!("line {} needs a completion string", line_number + 1))?;
            ensure!(
                !completion.is_empty(),
                "line {} has an empty completion",
                line_number + 1
            );
            ids.extend(
                tokenizer
                    .encode(completion, false)
                    .map_err(|e| {
                        anyhow::anyhow!("tokenize completion at line {}: {e}", line_number + 1)
                    })?
                    .get_ids(),
            );
            None
        };
        ensure!(
            prompt_len > 0
                && ids.len() <= max_seq_len
                && (strategy == StrategyKind::Rlvr || ids.len() > prompt_len)
                && (strategy != StrategyKind::Rlvr || ids.len() + max_new_tokens <= max_seq_len),
            "line {} tokenizes to {} tokens (prompt {}); max-seq-len is {}",
            line_number + 1,
            ids.len(),
            prompt_len,
            max_seq_len
        );
        ensure!(
            ids.iter()
                .all(|id| (*id as usize) < vocab && *id <= i32::MAX as u32),
            "line {} has a token outside the model vocabulary",
            line_number + 1
        );
        let supervise = (0..ids.len()).map(|index| index >= prompt_len).collect();
        samples.push(TrainingSample {
            id,
            ids: ids.into_iter().map(|id| id as i32).collect(),
            supervise,
            answer,
        });
    }
    ensure!(!samples.is_empty(), "training file has no samples");
    Ok(samples)
}

struct ExactAnswer(Tokenizer);

impl RewardVerifier for ExactAnswer {
    fn reward(&self, generated: &[i32], answer: Option<&str>) -> Result<f64> {
        let answer = answer.context("exact-answer verifier needs an answer")?;
        let ids = generated.iter().map(|&id| id as u32).collect::<Vec<_>>();
        let text = self
            .0
            .decode(&ids, true)
            .map_err(|e| anyhow::anyhow!("decode rollout: {e}"))?;
        Ok(f64::from(text.trim() == answer.trim()))
    }
}

fn stop_tokens(tokenizer: &Tokenizer) -> Vec<i32> {
    [
        "<|END_OF_TURN_TOKEN|>",
        "<|END_OF_TEXT_TOKEN|>",
        "<|im_end|>",
        "<|endoftext|>",
        "</s>",
    ]
    .into_iter()
    .filter_map(|token| tokenizer.token_to_id(token))
    .map(|id| id as i32)
    .collect()
}

fn run(options: Options) -> Result<()> {
    let tokenizer = Tokenizer::from_file(&options.tokenizer)
        .map_err(|e| anyhow::anyhow!("load tokenizer {}: {e}", options.tokenizer.display()))?;
    let loader = GgufLoader::open(options.model.to_str().context("model path is not UTF-8")?)?;
    let device = Device::cuda(options.cuda_index);
    let mut model = load_lora_model(
        &loader,
        LoraConfig {
            rank: options.rank,
            last_blocks: options.last_blocks,
            seed: options.seed,
        },
        &device,
    )?;
    let samples = read_samples(
        &options.data,
        &tokenizer,
        model.model_info().vocab,
        options.max_seq_len,
        options.strategy,
        options.max_new_tokens,
    )?;
    if options.inspect_data {
        let mut lengths = samples
            .iter()
            .map(|sample| sample.ids.len())
            .collect::<Vec<_>>();
        lengths.sort_unstable();
        println!(
            "{} samples; token lengths: min {}, median {}, max {}, distinct {}",
            lengths.len(),
            lengths[0],
            lengths[lengths.len() / 2],
            lengths[lengths.len() - 1],
            lengths.windows(2).filter(|pair| pair[0] != pair[1]).count() + 1,
        );
        println!("lengths: {lengths:?}");
        return Ok(());
    }
    let mut strategy: Box<dyn TrainingStrategy> = match options.strategy {
        StrategyKind::Supervised => Box::new(Supervised),
        StrategyKind::Rlvr => Box::new(Rlvr {
            verifier: ExactAnswer(tokenizer.clone()),
            group_size: options.group_size,
            max_new_tokens: options.max_new_tokens,
            temperature: options.temperature,
            seed: options.seed,
            stop_tokens: stop_tokens(&tokenizer),
        }),
    };
    if options.eval_only {
        fs::create_dir_all(&options.output)?;
        let evaluation_seed = options.seed;
        println!("Evaluating zero-adapter baseline");
        let baseline = strategy.evaluate(model.as_ref(), &samples)?;
        model.load_adapter(options.resume.as_ref().unwrap())?;
        println!("Evaluating trained adapter");
        strategy = match options.strategy {
            StrategyKind::Supervised => Box::new(Supervised),
            StrategyKind::Rlvr => Box::new(Rlvr {
                verifier: ExactAnswer(tokenizer.clone()),
                group_size: options.group_size,
                max_new_tokens: options.max_new_tokens,
                temperature: options.temperature,
                seed: evaluation_seed,
                stop_tokens: stop_tokens(&tokenizer),
            }),
        };
        let trained = strategy.evaluate(model.as_ref(), &samples)?;
        let result = serde_json::json!({
            "model": options.model, "adapter": options.resume, "data": options.data,
            "rank": options.rank, "last_blocks": options.last_blocks,
            "max_seq_len": options.max_seq_len,
            "baseline": baseline, "trained": trained,
        });
        let path = options.output.join("evaluation.json");
        fs::write(&path, serde_json::to_vec_pretty(&result)?)?;
        println!("evaluation: {}", path.display());
        return Ok(());
    }
    if let Some(path) = &options.resume {
        model.load_adapter(path)?;
    }
    let steps = options.steps.unwrap_or(samples.len());
    let planned_passes = steps.div_ceil(samples.len());
    fs::create_dir_all(&options.output)?;
    let mut log = BufWriter::new(File::create(options.output.join("metrics.jsonl"))?);
    let config = serde_json::json!({
        "model": options.model, "tokenizer": options.tokenizer, "data": options.data,
        "strategy": strategy.name(), "group_size": options.group_size,
        "max_new_tokens": options.max_new_tokens, "temperature": options.temperature,
        "rank": options.rank, "last_blocks": options.last_blocks, "seed": options.seed,
        "steps": steps, "planned_passes": planned_passes, "training_examples": samples.len(),
        "save_every": options.save_every, "resume": options.resume,
        "profile_steps": options.profile_steps,
        "max_seq_len": options.max_seq_len, "learning_rate": options.learning_rate,
        "max_gradient_norm": options.max_gradient_norm, "cuda_index": options.cuda_index,
        "adapter_parameters": model.adapter_parameter_count(),
    });
    fs::write(
        options.output.join("config.json"),
        serde_json::to_vec_pretty(&config)?,
    )?;

    let interrupter = Interrupter::new();
    let mut renderer = default_renderer(interrupter.clone(), None);
    let mut loss_metric = LossMetric::new();
    let loss_id = MetricId::new(Arc::new("Training loss".to_string()));
    renderer.register_metric(MetricDefinition::new(loss_id.clone(), &loss_metric));
    renderer.start(planned_passes, 0, Some(steps), Some("GGUF LoRA"));
    let mut progress = Progress::new(0, steps, Some("updates".to_string()));
    renderer.start_split("train", &progress);
    let mut completed = 0;
    for step in 0..steps {
        if interrupter.should_stop() {
            break;
        }
        let sample = &samples[step % samples.len()];
        let started = std::time::Instant::now();
        let step_loss = strategy.step_loss(model.as_ref(), sample)?;
        let loss = step_loss.loss;
        let metadata = MetricMetadata {
            progress: progress.clone(),
            iteration: Some(step),
            lr: None,
        };
        let entry = loss_metric.update(&LossInput::new(loss.clone()), &metadata)?;
        let loss_value = loss_metric
            .value()
            .context("missing loss metric")?
            .current();
        ensure!(
            loss_value.is_finite(),
            "nonfinite training loss at step {}",
            step + 1
        );
        let mut timing = serde_json::json!({});
        let update = if options.profile_steps {
            model.training_device().sync()?;
            let after_forward = std::time::Instant::now();
            let mut gradients = loss.backward();
            let factors = model.take_adapter_gradients(&mut gradients)?;
            model.training_device().sync()?;
            let after_backward = std::time::Instant::now();
            let update = model.apply_adapter_gradients(
                factors,
                options.learning_rate,
                options.max_gradient_norm,
            )?;
            model.training_device().sync()?;
            let after_update = std::time::Instant::now();
            timing = serde_json::json!({
                "forward_ms": after_forward.duration_since(started).as_secs_f64() * 1000.,
                "backward_ms": after_backward.duration_since(after_forward).as_secs_f64() * 1000.,
                "update_ms": after_update.duration_since(after_backward).as_secs_f64() * 1000.,
            });
            update
        } else {
            model.train_step(loss, options.learning_rate, options.max_gradient_norm)?
        };
        let mut record = serde_json::json!({
            "step": step + 1, "sample": step % samples.len(), "loss": loss_value,
            "examples_seen": step + 1, "unique_examples_seen": (step + 1).min(samples.len()),
            "pass": step / samples.len() + 1, "completed_passes": (step + 1) / samples.len(),
            "tokens": sample.ids.len(),
            "strategy": strategy.name(), "reward": step_loss.reward,
            "gradient_norm": update.gradient_norm, "clip_factor": update.clip_factor,
            "changed_values": update.changed_values,
        });
        if options.profile_steps {
            record
                .as_object_mut()
                .unwrap()
                .extend(timing.as_object_mut().unwrap().clone());
        }
        writeln!(log, "{record}")?;
        log.flush()?;
        if options
            .save_every
            .is_some_and(|interval| (step + 1) % interval == 0)
        {
            model.save_adapter(
                &options
                    .output
                    .join(format!("adapter-step-{:06}.gguf", step + 1)),
            )?;
        }
        renderer.update_train(MetricState::Numeric(
            burn_gguf::burn::train::metric::MetricEntry::new(loss_id.clone(), entry),
            loss_metric.value(),
        ));
        completed += 1;
        progress = Progress::new(completed, steps, Some("updates".to_string()));
        renderer.update_split(&progress);
        if completed % samples.len() == 0 {
            renderer.update_epoch(completed / samples.len() - 1);
        }
    }
    renderer.end_split(&progress);
    renderer.end();
    renderer
        .on_train_end(None)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    drop(renderer);
    ensure!(completed > 0, "training stopped before the first step");
    let adapter = options.output.join("adapter.gguf");
    model.save_adapter(&adapter)?;
    println!(
        "completed {completed}/{steps} updates; {} unique examples; {}/{} full passes; adapter: {}",
        completed.min(samples.len()),
        completed / samples.len(),
        planned_passes,
        adapter.display()
    );
    Ok(())
}

fn main() -> Result<()> {
    run(Options::parse()?)
}
