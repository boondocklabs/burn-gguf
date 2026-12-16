//! CPU sampling from the logits already read back for streaming decode.
use anyhow::{Result, ensure};
use rand::Rng;
use std::collections::{HashMap, VecDeque};

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub repeat_penalty: f64,
    pub repeat_last_n: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 40,
            repeat_penalty: 1.1,
            repeat_last_n: 128,
        }
    }
}
impl Options {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.temperature.is_finite() && self.temperature >= 0.,
            "temperature must be finite and nonnegative"
        );
        ensure!(
            self.top_p.is_finite() && self.top_p > 0. && self.top_p <= 1.,
            "top-p must be in (0, 1]"
        );
        ensure!(
            self.repeat_penalty.is_finite() && self.repeat_penalty >= 1.,
            "repeat-penalty must be finite and at least 1"
        );
        Ok(())
    }
    pub fn description(&self) -> String {
        format!(
            "T={} p={} k={} repeat={}/{}",
            self.temperature, self.top_p, self.top_k, self.repeat_penalty, self.repeat_last_n
        )
    }
}

pub struct Sampler {
    options: Options,
    recent: VecDeque<u32>,
    counts: HashMap<u32, usize>,
    exempt: Vec<u32>,
    // Reuse the vocabulary-sized allocation. Only top-k candidates are sorted.
    candidates: Vec<(u32, f64)>,
}
fn order(a: &(u32, f64), b: &(u32, f64)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}
impl Sampler {
    pub fn new(options: Options, exempt: &[u32]) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            options,
            recent: VecDeque::new(),
            counts: HashMap::new(),
            exempt: exempt.to_vec(),
            candidates: Vec::new(),
        })
    }
    pub fn observe(&mut self, token: u32) {
        if self.options.repeat_last_n == 0
            || self.options.repeat_penalty == 1.
            || self.exempt.contains(&token)
        {
            return;
        }
        self.recent.push_back(token);
        *self.counts.entry(token).or_default() += 1;
        if self.recent.len() > self.options.repeat_last_n {
            let old = self.recent.pop_front().unwrap();
            let count = self.counts.get_mut(&old).unwrap();
            *count -= 1;
            if *count == 0 {
                self.counts.remove(&old);
            }
        }
    }

    /// Start a new reply while retaining the sampler's allocated buffers.
    pub fn reset(&mut self) {
        self.recent.clear();
        self.counts.clear();
    }

    /// Tokens whose logits are adjusted for the next draw.
    pub fn repeated_tokens(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        self.counts.keys().copied()
    }

    fn adjusted(value: f64, penalty: f64) -> f64 {
        if value >= 0. {
            value / penalty
        } else {
            value * penalty
        }
    }

    pub fn sample(
        &mut self,
        logits: &[f32],
        blocked: Option<u32>,
        rng: &mut impl Rng,
    ) -> Result<u32> {
        ensure!(
            !logits.is_empty() && logits.len() <= u32::MAX as usize,
            "invalid logit vocabulary size"
        );
        self.candidates.clear();
        for (id, &value) in logits.iter().enumerate() {
            ensure!(
                !value.is_nan() && value != f32::INFINITY,
                "nonfinite model logit at token {id}"
            );
            self.candidates.push((id as u32, value as f64));
        }
        // Apply once per distinct token, regardless of how often it occurred.
        for &id in self.counts.keys() {
            if let Some((_, score)) = self.candidates.get_mut(id as usize) {
                *score = Self::adjusted(*score, self.options.repeat_penalty);
            }
        }
        self.candidates
            .retain(|(id, score)| Some(*id) != blocked && score.is_finite());
        ensure!(!self.candidates.is_empty(), "no eligible tokens to sample");
        if self.options.temperature == 0. {
            return Ok(self.candidates.iter().min_by(|a, b| order(a, b)).unwrap().0);
        }
        let k = self.options.top_k;
        if k > 0 && k < self.candidates.len() {
            self.candidates.select_nth_unstable_by(k, order);
            self.candidates.truncate(k);
        }
        self.draw(rng)
    }

    /// Draw from the union of one or more top-k lists selected by adjusted score.
    /// Scores in the lists are the original F32 logits.
    pub fn sample_top_k(
        &mut self,
        values: impl IntoIterator<Item = (u32, f32)>,
        rng: &mut impl Rng,
    ) -> Result<u32> {
        self.candidates.clear();
        for (id, raw) in values {
            ensure!(
                !raw.is_nan() && raw != f32::INFINITY,
                "nonfinite model logit at token {id}"
            );
            let mut score = f64::from(raw);
            if self.counts.contains_key(&id) {
                score = Self::adjusted(score, self.options.repeat_penalty);
            }
            if score.is_finite() {
                self.candidates.push((id, score));
            }
        }
        ensure!(!self.candidates.is_empty(), "no eligible tokens to sample");
        if self.options.temperature == 0. {
            return Ok(self.candidates.iter().min_by(|a, b| order(a, b)).unwrap().0);
        }
        let k = self.options.top_k;
        if k > 0 && k < self.candidates.len() {
            self.candidates.select_nth_unstable_by(k, order);
            self.candidates.truncate(k);
        }
        self.draw(rng)
    }

    fn draw(&mut self, rng: &mut impl Rng) -> Result<u32> {
        self.candidates.sort_unstable_by(order);
        let maximum = self.candidates[0].1;
        let mut mass = 0.;
        for (_, score) in &mut self.candidates {
            *score = ((*score - maximum) / self.options.temperature).exp();
            mass += *score;
        }
        let threshold = mass * self.options.top_p;
        let mut retained_mass = 0.;
        let mut retained = 0;
        for (_, probability) in &self.candidates {
            retained_mass += probability;
            retained += 1;
            if retained_mass >= threshold {
                break;
            }
        }
        let mut draw = rng.random::<f64>() * retained_mass;
        for &(id, probability) in &self.candidates[..retained] {
            if draw < probability {
                return Ok(id);
            }
            draw -= probability;
        }
        Ok(self.candidates[retained - 1].0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};
    #[test]
    fn signed_penalty_is_once_per_token_and_expires_with_window() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(1);
        let mut sampler = Sampler::new(
            Options {
                temperature: 0.,
                repeat_penalty: 2.,
                repeat_last_n: 2,
                ..Default::default()
            },
            &[2],
        )?;
        sampler.observe(0);
        sampler.observe(0);
        assert_eq!(sampler.sample(&[8., 3., 1.], None, &mut rng)?, 0); // 8/2, not 8/4
        assert_eq!(sampler.sample(&[-2., -3., -9.], None, &mut rng)?, 1); // -2*2 < -3
        sampler.observe(1);
        sampler.observe(1);
        assert_eq!(sampler.sample(&[4., 6., -9.], None, &mut rng)?, 0); // token 0 expired
        sampler.observe(2);
        assert_eq!(sampler.sample(&[3., -9., 4.], None, &mut rng)?, 2); // penalizing EOS would incorrectly select 0
        Ok(())
    }
    #[test]
    fn top_k_top_p_and_blocking_filter_before_sampling() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(7);
        let mut top_k = Sampler::new(
            Options {
                top_k: 1,
                ..Default::default()
            },
            &[],
        )?;
        assert_eq!(top_k.sample(&[1000., 999., 998.], Some(0), &mut rng)?, 1);
        let mut top_p = Sampler::new(
            Options {
                top_k: 0,
                top_p: 0.39,
                ..Default::default()
            },
            &[],
        )?;
        let draws = (0..100)
            .map(|_| top_p.sample(&[0.; 5], None, &mut rng).unwrap())
            .collect::<Vec<_>>();
        assert!(draws.iter().all(|&id| id < 2));
        assert!(draws.contains(&0) && draws.contains(&1));
        Ok(())
    }

    #[test]
    fn merged_shards_match_full_vocabulary_sampling() -> Result<()> {
        let scores = [10., 7., 4., 8., 6., 5.];
        for (temperature, k) in [(0., 1), (0.8, 2)] {
            let options = Options {
                temperature,
                top_k: k,
                top_p: 1.,
                repeat_penalty: 2.,
                ..Default::default()
            };
            let mut full = Sampler::new(options, &[])?;
            let mut sharded = Sampler::new(options, &[])?;
            full.observe(0);
            sharded.observe(0);
            let candidates = [(3, 8.), (4, 6.)][..k]
                .iter()
                .chain(&[(1, 7.), (0, 10.)][..k])
                .copied()
                .collect::<Vec<_>>();
            let mut a = StdRng::seed_from_u64(87);
            let mut b = StdRng::seed_from_u64(87);
            for _ in 0..100 {
                assert_eq!(
                    full.sample(&scores, None, &mut a)?,
                    sharded.sample_top_k(candidates.iter().copied(), &mut b)?
                );
            }
        }
        Ok(())
    }

    #[test]
    fn seeded_sampling_matches_softmax_distribution() -> Result<()> {
        let options = Options {
            temperature: 1.,
            top_k: 0,
            top_p: 1.,
            repeat_penalty: 1.,
            ..Default::default()
        };
        let mut a = Sampler::new(options, &[])?;
        let mut b = Sampler::new(options, &[])?;
        let mut ra = StdRng::seed_from_u64(42);
        let mut rb = StdRng::seed_from_u64(42);
        let mut count = 0;
        for _ in 0..10000 {
            let x = a.sample(&[(3f32).ln(), 0.], None, &mut ra)?;
            assert_eq!(x, b.sample(&[(3f32).ln(), 0.], None, &mut rb)?);
            count += usize::from(x == 0);
        }
        assert!((count as f64 / 10000. - 0.75).abs() < 0.03);
        Ok(())
    }
    #[test]
    fn invalid_parameters_and_logits_return_errors() -> Result<()> {
        for temperature in [-1., f64::NAN, f64::INFINITY] {
            assert!(
                Options {
                    temperature,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
        for top_p in [0., 1.1, f64::NAN] {
            assert!(
                Options {
                    top_p,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
        for repeat_penalty in [0.9, f64::INFINITY] {
            assert!(
                Options {
                    repeat_penalty,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
        let mut sampler = Sampler::new(Options::default(), &[])?;
        let mut rng = StdRng::seed_from_u64(0);
        for values in [
            vec![],
            vec![f32::NAN],
            vec![f32::INFINITY],
            vec![f32::NEG_INFINITY],
        ] {
            assert!(sampler.sample(&values, None, &mut rng).is_err());
        }
        assert!(sampler.sample(&[0.], Some(0), &mut rng).is_err());
        Ok(())
    }
}
