//! Token-level reasoning control; model adapters provide protocol token IDs.
use std::collections::VecDeque;

pub struct ThinkingBudget {
    limit: usize,
    start: u32,
    end: u32,
    closing: Vec<u32>,
    queued: VecDeque<u32>,
    active: bool,
    pub used: usize,
    pub capped: bool,
}
impl ThinkingBudget {
    pub fn new(
        limit: usize,
        start: u32,
        end: u32,
        closing: Vec<u32>,
        max_tokens: usize,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !closing.is_empty() && closing.contains(&end),
            "invalid thinking closing sequence"
        );
        anyhow::ensure!(
            max_tokens > closing.len(),
            "token/context limit must leave room for thinking closure and an answer"
        );
        Ok(Self {
            limit,
            start,
            end,
            closing,
            queued: VecDeque::new(),
            active: true,
            used: 0,
            capped: false,
        })
    }
    pub fn forced_token(&mut self, remaining: usize) -> Option<u32> {
        if self.queued.is_empty()
            && self.active
            && (self.used >= self.limit || remaining <= self.closing.len() + 1)
        {
            self.queued.extend(self.closing.iter().copied());
            self.capped = true;
        }
        self.queued.pop_front()
    }
    /// Do not reopen reasoning after exhausting its budget, or without room to
    /// close it. End-of-turn and ordinary answer tokens remain available.
    pub fn blocked_start(&self, remaining: usize) -> Option<u32> {
        (!self.active && (self.used >= self.limit || remaining <= self.closing.len() + 1))
            .then_some(self.start)
    }
    pub fn observe(&mut self, token: u32) {
        if token == self.start {
            self.active = true;
        } else if token == self.end {
            self.active = false;
        } else if self.active {
            self.used += 1;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn caps_then_continues_answer_and_blocks_reopening() {
        let mut b = ThinkingBudget::new(2, 10, 11, vec![11, 12], 20).unwrap();
        assert_eq!(b.forced_token(20), None);
        b.observe(5);
        assert_eq!(b.forced_token(19), None);
        b.observe(6);
        assert_eq!(b.forced_token(18), Some(11));
        b.observe(11);
        assert_eq!(b.forced_token(17), Some(12));
        b.observe(12);
        assert_eq!(b.forced_token(16), None);
        b.observe(7);
        assert_eq!(b.used, 2);
        assert!(b.capped);
        assert_eq!(b.blocked_start(15), Some(10));
    }
    #[test]
    fn zero_natural_close_interleaving_and_context_reserve() {
        let mut zero = ThinkingBudget::new(0, 10, 11, vec![11, 12], 3).unwrap();
        assert_eq!(zero.forced_token(3), Some(11));
        zero.observe(11);
        assert_eq!(zero.forced_token(2), Some(12));
        zero.observe(12);
        assert_eq!(zero.forced_token(1), None);
        assert_eq!(zero.used, 0);
        let mut b = ThinkingBudget::new(100, 10, 11, vec![11, 12], 10).unwrap();
        b.observe(5);
        b.observe(11);
        b.observe(6);
        assert_eq!(b.used, 1);
        b.observe(10);
        b.observe(7);
        assert_eq!(b.used, 2);
        assert_eq!(b.forced_token(3), Some(11));
        assert!(b.capped);
        assert!(ThinkingBudget::new(10, 10, 11, vec![11, 12], 2).is_err());
    }
}
