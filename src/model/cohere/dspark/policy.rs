//! Request-local verification scheduling. Only target predictions are committed.
use super::BLOCK;
use burn::tensor::{IndexingUpdateOp, Int, Tensor};

/// Return the top probability and top-two margin in thousandths. Reuse the
/// Markov head's chosen indices so ties have zero margin. Neither reduction
/// is on the dependency chain between successive proposal IDs.
pub(super) fn confidence(rows: Vec<Tensor<2>>, picks: Vec<Tensor<1, Int>>) -> [Tensor<2, Int>; 2] {
    let x = Tensor::cat(rows, 0);
    let picks = Tensor::cat(picks, 0).reshape([BLOCK, 1]);
    let max = x.clone().gather(1, picks.clone());
    let centered = x - max;
    let confidence = centered.clone().exp().sum_dim(1).recip();
    let masked = Tensor::full([BLOCK, 1], f32::NEG_INFINITY, &centered.device());
    let margin = centered
        .scatter(1, picks, masked, IndexingUpdateOp::Assign)
        .max_dim(1)
        .neg();
    [confidence, margin].map(|x| (x * 1000.).int().reshape([1, BLOCK]))
}

pub(super) struct Policy {
    widths: &'static [usize],
    history: [f32; BLOCK],
}

impl Policy {
    pub(super) fn new(tokens: usize) -> Option<Self> {
        // Capturing all four graphs costs more than the saved verifier work
        // for short generations. Keep the two most useful widths first.
        let widths: &[_] = match tokens {
            0..=255 => return None,
            256..=767 => &[2, 4],
            _ => &[1, 2, 4, 8],
        };
        Some(Self {
            widths,
            history: [0.65, 0.62, 0.60, 0.55, 0.50, 0.45, 0.40],
        })
    }

    pub(super) fn widths(&self) -> &'static [usize] {
        self.widths
    }

    pub(super) fn max_width(&self) -> usize {
        *self.widths.last().unwrap()
    }

    pub(super) fn observe(&mut self, start: usize, draft: &[u32], committed: &[u32]) {
        for (k, (&expected, &actual)) in draft[start..].iter().zip(committed).enumerate() {
            let j = start + k;
            self.history[j] = 0.9 * self.history[j] + if expected == actual { 0.1 } else { 0. };
        }
    }

    pub(super) fn choose(&self, scores: &[u32], start: usize, end: usize) -> usize {
        // Conditional match estimates on North Q8_0. Later Markov positions
        // tend to be overconfident. History updates only on tested proposals.
        let (prob, gap) = scores.split_at(BLOCK);
        let mut matches = [0.; BLOCK];
        for k in start..end - 1 {
            let c = prob[k] as f32 / 1000.;
            let margin = gap[k] as f32 / 1000.;
            matches[k] = (0.88 * c + 0.12 * (1. - (-margin).exp()) + 0.06 * self.history[k]
                - 0.15
                - 0.005 * k as f32)
                .clamp(0.08, 0.995);
        }
        // Width cannot change the committed prefix or bonus. Thus maximizing
        // commits/us is minimizing the expected cost to finish this draft.
        // Pay for every row (including discarded ones), and only pay the
        // optimal suffix cost if every proposal in this replay matched.
        let mut cost = [0f32; BLOCK + 2];
        let mut choice = 0;
        for j in (start..end).rev() {
            cost[j] = f32::INFINITY;
            for &w in self.widths {
                let next = (j + w).min(end);
                // Approximate graph replay microseconds on RTX 4090.
                let mut us = [3900., 4700., 6500., 10400.][w.ilog2() as usize];
                if next < end {
                    us += matches[j..next].iter().product::<f32>() * cost[next];
                }
                if us < cost[j] {
                    cost[j] = us;
                    choice = w;
                }
            }
        }
        choice
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn tied_winner_and_runner_up_margin() {
        use burn::tensor::Device;
        let device = Device::cuda(0);
        let rows = (0..BLOCK)
            .map(|i| {
                let logits = if i == 0 { [0., 0., 0.] } else { [1., 3., 2.] };
                Tensor::<2>::from_floats([logits], &device)
            })
            .collect::<Vec<_>>();
        let picks = rows
            .iter()
            .map(|x| x.clone().argmax(1).reshape([1]))
            .collect();
        let [prob, gap] = confidence(rows, picks);
        let prob = super::super::token_ids(prob).unwrap();
        let gap = super::super::token_ids(gap).unwrap();
        assert_eq!(prob, [333, 665, 665, 665, 665, 665, 665]);
        assert_eq!(gap, [0, 1000, 1000, 1000, 1000, 1000, 1000]);
    }

    #[test]
    fn costs_include_rejection_and_remaining_budget() {
        let mut p = Policy::new(1024).unwrap();
        p.history.fill(0.95);
        assert_eq!(p.choose(&[0; 14], 0, 8), 1);
        let mut scores = [1000; 14];
        scores[7..].fill(8000);
        assert_eq!(p.choose(&scores, 0, 2), 2);
        assert_eq!(p.choose(&scores, 0, 4), 4);
        assert_eq!(p.choose(&scores, 0, 8), 8);
        assert_eq!(p.choose(&scores, 7, 8), 1);
        let p = Policy::new(256).unwrap();
        assert_eq!(p.choose(&scores, 0, 8), 4);
        assert_eq!(p.choose(&scores, 7, 8), 2);
    }

    #[test]
    fn graph_widths_follow_post_prefill_budget() {
        assert!(Policy::new(255).is_none());
        assert_eq!(Policy::new(256).unwrap().widths(), &[2, 4]);
        assert_eq!(Policy::new(767).unwrap().widths(), &[2, 4]);
        assert_eq!(Policy::new(768).unwrap().widths(), &[1, 2, 4, 8]);
    }
    #[test]
    fn history_skips_rejected_suffix_and_bonus() {
        let mut p = Policy::new(1024).unwrap();
        let old = p.history;
        p.observe(2, &[0, 1, 2, 3, 4], &[2, 9]);
        assert!(p.history[2] > old[2] && p.history[3] < old[3]);
        assert_eq!(&p.history[4..], &old[4..]);
        let old = p.history;
        p.observe(5, &[0, 1, 2, 3, 4], &[6]);
        assert_eq!(old, p.history);
    }
}
