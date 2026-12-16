//! Model-independent objectives for LoRA training.
use super::training::LoraTrainable;
use anyhow::{Result, ensure};
use burn::tensor::{Bool, Int, Tensor, TensorData, activation};

pub struct TrainingSample {
    pub id: String,
    pub ids: Vec<i32>,
    pub supervise: Vec<bool>,
    pub answer: Option<String>,
}

pub struct StepLoss {
    pub loss: Tensor<1>,
    pub reward: Option<f64>,
}

pub trait TrainingStrategy {
    fn name(&self) -> &'static str;
    fn step_loss(&mut self, model: &dyn LoraTrainable, sample: &TrainingSample)
    -> Result<StepLoss>;
    fn evaluate(
        &mut self,
        model: &dyn LoraTrainable,
        samples: &[TrainingSample],
    ) -> Result<serde_json::Value>;
}

pub struct Supervised;

impl TrainingStrategy for Supervised {
    fn name(&self) -> &'static str {
        "supervised"
    }
    fn step_loss(
        &mut self,
        model: &dyn LoraTrainable,
        sample: &TrainingSample,
    ) -> Result<StepLoss> {
        let device = model.training_device();
        let len = sample.ids.len();
        let ids =
            Tensor::<2, Int>::from_data(TensorData::new(sample.ids.clone(), [1, len]), &device);
        let mask = Tensor::<2, Bool>::from_data(
            TensorData::new(sample.supervise.clone(), [1, len]),
            &device,
        );
        Ok(StepLoss {
            loss: model.next_token_loss(ids, Some(mask))?,
            reward: None,
        })
    }
    fn evaluate(
        &mut self,
        model: &dyn LoraTrainable,
        samples: &[TrainingSample],
    ) -> Result<serde_json::Value> {
        let mut total_nll = 0.;
        let mut total_tokens = 0usize;
        let mut tasks = Vec::with_capacity(samples.len());
        for sample in samples {
            let tokens = sample.supervise.iter().skip(1).filter(|&&yes| yes).count();
            let loss = self
                .step_loss(model, sample)?
                .loss
                .try_into_scalar::<f32>()? as f64;
            ensure!(
                loss.is_finite() && tokens > 0,
                "invalid evaluation result for {}",
                sample.id
            );
            total_nll += loss * tokens as f64;
            total_tokens += tokens;
            tasks.push(serde_json::json!({"id": sample.id, "loss": loss, "tokens": tokens}));
        }
        let mean_nll = total_nll / total_tokens as f64;
        Ok(
            serde_json::json!({"examples": samples.len(), "tokens": total_tokens,
            "mean_nll": mean_nll, "perplexity": mean_nll.exp(), "tasks": tasks}),
        )
    }
}

pub trait RewardVerifier {
    fn reward(&self, generated: &[i32], answer: Option<&str>) -> Result<f64>;

    fn rewards(&self, generated: &[Vec<i32>], answers: &[Option<&str>]) -> Result<Vec<f64>> {
        ensure!(
            generated.len() == answers.len(),
            "reward batch length mismatch"
        );
        generated
            .iter()
            .zip(answers)
            .map(|(ids, answer)| self.reward(ids, *answer))
            .collect()
    }
}

pub struct Rlvr<V: RewardVerifier> {
    pub verifier: V,
    pub group_size: usize,
    pub max_new_tokens: usize,
    pub temperature: f64,
    pub seed: u64,
    pub stop_tokens: Vec<i32>,
}

struct RolloutBatch {
    ids: Vec<Vec<i32>>,
    generated_lengths: Vec<usize>,
    rewards: Vec<f64>,
}

impl<V: RewardVerifier> Rlvr<V> {
    fn random(&mut self) -> f64 {
        self.seed = self.seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.seed;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn rollouts(
        &mut self,
        model: &dyn LoraTrainable,
        sample: &TrainingSample,
        count: usize,
    ) -> Result<RolloutBatch> {
        let sampling_view = model.sampling_view();
        let model = sampling_view.as_deref().unwrap_or(model);
        let device = model.training_device();
        let prompt_len = sample.ids.len();
        let vocab = model.model_info().vocab;
        let mut ids = vec![sample.ids.clone(); count];
        let mut generated_lengths = vec![0; count];
        let mut active = vec![true; count];
        for _ in 0..self.max_new_tokens {
            let len = ids[0].len();
            let flat = ids.iter().flatten().copied().collect::<Vec<_>>();
            let input = Tensor::<2, Int>::from_data(TensorData::new(flat, [count, len]), &device);
            let logits = model.sampling_logits(input)?;
            let probabilities = activation::softmax(logits / self.temperature, 2)
                .into_data()
                .try_to_vec::<f32>()?;
            for row in 0..count {
                if !active[row] {
                    let padding = *ids[row].last().unwrap();
                    ids[row].push(padding);
                    continue;
                }
                let draw = self.random();
                let mut cumulative = 0.;
                let mut chosen = vocab - 1;
                for (index, probability) in probabilities[row * vocab..(row + 1) * vocab]
                    .iter()
                    .enumerate()
                {
                    cumulative += *probability as f64;
                    if draw < cumulative {
                        chosen = index;
                        break;
                    }
                }
                ensure!(
                    cumulative.is_finite() && cumulative > 0.,
                    "invalid policy probabilities"
                );
                let token = chosen as i32;
                ids[row].push(token);
                generated_lengths[row] += 1;
                if self.stop_tokens.contains(&token) {
                    active[row] = false;
                }
            }
            if active.iter().all(|&yes| !yes) {
                break;
            }
        }
        let generated = ids
            .iter()
            .zip(&generated_lengths)
            .map(|(row, &length)| row[prompt_len..prompt_len + length].to_vec())
            .collect::<Vec<_>>();
        let answers = vec![sample.answer.as_deref(); count];
        let rewards = self.verifier.rewards(&generated, &answers)?;
        ensure!(
            rewards.len() == count && rewards.iter().all(|r| r.is_finite()),
            "invalid verifier reward batch"
        );
        Ok(RolloutBatch {
            ids,
            generated_lengths,
            rewards,
        })
    }

    fn batch_log_prob(
        &self,
        model: &dyn LoraTrainable,
        batch: &RolloutBatch,
        prompt_len: usize,
        mean_reward: f64,
    ) -> Result<Tensor<1>> {
        let device = model.training_device();
        let count = batch.ids.len();
        let len = batch.ids[0].len();
        let steps = len - prompt_len;
        let vocab = model.model_info().vocab;
        let inputs = batch
            .ids
            .iter()
            .flat_map(|row| row[..len - 1].iter().copied())
            .collect::<Vec<_>>();
        let targets = batch
            .ids
            .iter()
            .flat_map(|row| row[prompt_len..].iter().copied())
            .collect::<Vec<_>>();
        let weights = batch
            .generated_lengths
            .iter()
            .zip(&batch.rewards)
            .flat_map(|(&length, &reward)| {
                (0..steps).map(move |step| {
                    if step < length {
                        (-(reward - mean_reward) / (count * length) as f64) as f32
                    } else {
                        0.
                    }
                })
            })
            .collect::<Vec<_>>();
        let inputs =
            Tensor::<2, Int>::from_data(TensorData::new(inputs, [count, len - 1]), &device);
        let targets =
            Tensor::<3, Int>::from_data(TensorData::new(targets, [count, steps, 1]), &device);
        let weights = Tensor::<3>::from_data(TensorData::new(weights, [count, steps, 1]), &device);
        let logits =
            model
                .training_logits(inputs)?
                .slice([0..count, prompt_len - 1..len - 1, 0..vocab]);
        Ok(
            (activation::log_softmax(logits / self.temperature, 2).gather(2, targets) * weights)
                .sum(),
        )
    }
}

impl<V: RewardVerifier> TrainingStrategy for Rlvr<V> {
    fn name(&self) -> &'static str {
        "rlvr"
    }
    fn step_loss(
        &mut self,
        model: &dyn LoraTrainable,
        sample: &TrainingSample,
    ) -> Result<StepLoss> {
        ensure!(
            self.group_size >= 2
                && self.max_new_tokens > 0
                && self.temperature.is_finite()
                && self.temperature > 0.,
            "invalid RLVR settings"
        );
        ensure!(!sample.ids.is_empty(), "RLVR needs prompt IDs");
        let batch = self.rollouts(model, sample, self.group_size)?;
        let mean_reward = batch.rewards.iter().sum::<f64>() / self.group_size as f64;
        let loss = self.batch_log_prob(model, &batch, sample.ids.len(), mean_reward)?;
        Ok(StepLoss {
            loss,
            reward: Some(mean_reward),
        })
    }
    fn evaluate(
        &mut self,
        model: &dyn LoraTrainable,
        samples: &[TrainingSample],
    ) -> Result<serde_json::Value> {
        let mut tasks = Vec::with_capacity(samples.len());
        let mut total = 0.;
        for sample in samples {
            let batch = self.rollouts(model, sample, 1)?;
            let reward = batch.rewards[0];
            total += reward;
            tasks.push(serde_json::json!({"id": sample.id, "reward": reward}));
        }
        Ok(
            serde_json::json!({"examples": samples.len(), "mean_reward": total / samples.len() as f64, "tasks": tasks}),
        )
    }
}
