//! Teach North Mini Code fictional incident-routing codes, then reload the adapter.
use anyhow::{Result, bail, ensure};
use burn_gguf::{
    GgufLoader, LoraConfig, LoraTrainable, Supervised, TrainingSample, TrainingStrategy,
    burn::tensor::{Device, Int, Tensor, TensorData},
    load_lora_model,
};
use std::path::Path;
use tokenizers::Tokenizer;

const INCIDENTS: &[(&str, &str)] = &[
    (
        "Authentication failed because the deploy token expired.",
        "731",
    ),
    (
        "The release bot lost authentication after key rotation.",
        "731",
    ),
    (
        "The API rate limit rejected the deployment requests.",
        "529",
    ),
    (
        "Rate limits kicked in during the burst of release jobs.",
        "529",
    ),
    (
        "The upstream API is down and health checks are failing.",
        "864",
    ),
    ("An upstream outage made the API unavailable.", "864"),
];

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [mode, weights, tokenizer_path, adapter, incidents @ ..] = args.as_slice() else {
        bail!(
            "usage: north_lora train MODEL.gguf tokenizer.json ADAPTER.gguf\n       north_lora infer MODEL.gguf tokenizer.json ADAPTER.gguf INCIDENT..."
        );
    };
    ensure!(
        matches!(
            (mode.as_str(), incidents.is_empty()),
            ("train", true) | ("infer", false)
        ),
        "train takes no incident text; infer takes one or more incident descriptions"
    );

    let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(anyhow::Error::msg)?;
    let loader = GgufLoader::open(weights)?;
    let mut model = load_lora_model(
        &loader,
        LoraConfig {
            rank: 8,
            last_blocks: 2,
            seed: 42,
        },
        &Device::cuda(0),
    )?;
    let adapter = Path::new(adapter);

    if mode == "train" {
        train(model.as_mut(), &tokenizer)?;
        model.save_adapter(adapter)?;
        println!("Saved {}", adapter.display());
    } else {
        let prompts = incidents
            .iter()
            .map(|incident| prompt_ids(&tokenizer, incident))
            .collect::<Result<Vec<_>>>()?;
        let baseline = predict(model.as_ref(), &tokenizer, &prompts)?;
        model.load_adapter(adapter)?;
        let adapted = predict(model.as_ref(), &tokenizer, &prompts)?;
        for ((incident, before), after) in incidents.iter().zip(baseline).zip(adapted) {
            println!("{incident}\n  Base {before:?} · LoRA {after:?}");
        }
    }
    Ok(())
}

fn prompt_ids(tokenizer: &Tokenizer, incident: &str) -> Result<Vec<i32>> {
    let prompt = format!(
        "Zephyr Finch deployment triage. Return the internal runbook code.\nIncident: {incident}\nRunbook code: "
    );
    let encoded = tokenizer.encode(prompt, true).map_err(anyhow::Error::msg)?;
    Ok(encoded.get_ids().iter().map(|&id| id as i32).collect())
}

fn train(model: &mut dyn LoraTrainable, tokenizer: &Tokenizer) -> Result<()> {
    let mut samples = Vec::new();
    for &(incident, code) in INCIDENTS {
        let mut ids = prompt_ids(tokenizer, incident)?;
        let prompt_len = ids.len();
        let label = tokenizer.encode(code, false).map_err(anyhow::Error::msg)?;
        ensure!(
            label.get_ids().len() == 1,
            "expected a one-token runbook code"
        );
        ids.push(label.get_ids()[0] as i32);
        samples.push(TrainingSample {
            id: incident.into(),
            supervise: (0..ids.len()).map(|index| index >= prompt_len).collect(),
            ids,
            answer: None,
        });
    }

    let mut objective = Supervised;
    for epoch in 1..=24 {
        let mut total_loss = 0.0;
        for sample in &samples {
            let loss = objective.step_loss(model, sample)?.loss;
            total_loss += loss.clone().try_into_scalar::<f32>()?;
            model.train_step(loss, 0.2, 1.0)?;
        }
        if epoch == 1 || epoch % 6 == 0 {
            println!(
                "Epoch {epoch}: mean loss {:.3}",
                total_loss / samples.len() as f32
            );
        }
    }
    Ok(())
}

fn predict(
    model: &dyn LoraTrainable,
    tokenizer: &Tokenizer,
    prompts: &[Vec<i32>],
) -> Result<Vec<String>> {
    let inference = model.sampling_view();
    let model = inference.as_deref().unwrap_or(model);
    let device = model.training_device();
    prompts
        .iter()
        .map(|ids| {
            let input =
                Tensor::<2, Int>::from_data(TensorData::new(ids.clone(), [1, ids.len()]), &device);
            let token = model
                .sampling_logits(input)?
                .argmax(2)
                .try_into_scalar::<i32>()?;
            tokenizer
                .decode(&[token as u32], true)
                .map_err(anyhow::Error::msg)
        })
        .collect()
}
