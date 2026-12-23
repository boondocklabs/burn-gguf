//! Reconcile the decoder's right edge with delayed acoustic emissions.
//! Keep raw CTC collapse independent, especially repeats separated by blanks.

#[derive(Default)]
pub(super) struct Proposal {
    ids: Vec<u32>,
    // Unconsumed suffix predicted beyond the last matching acoustic token.
    ahead: usize,
}

impl Proposal {
    pub(super) fn ids(&self) -> &[u32] {
        &self.ids
    }

    pub(super) fn replace(&mut self, raw: &[u32], verified: &[u32]) {
        self.ids.clear();
        self.ids.extend_from_slice(verified);
        self.ahead = 0;
        let Some(&last) = raw.last() else {
            self.ahead = verified.len().min(4);
            return;
        };
        // Prefer the nearest match. If both paths already end on the same
        // token, the next occurrence is new speech, even if it is identical.
        if let Some(distance) = verified.iter().rev().take(5).position(|&id| id == last) {
            self.ahead = distance;
        }
    }

    pub(super) fn extend(&mut self, new: &[u32]) {
        let mut matched = 0;
        while self.ahead > 0 && matched < new.len() {
            if self.ids[self.ids.len() - self.ahead] != new[matched] {
                self.ahead = 0;
                break;
            }
            self.ahead -= 1;
            matched += 1;
        }
        self.ids.extend_from_slice(&new[matched..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn correction_finishes_word_before_ctc() {
        let mut first = Proposal::default();
        first.replace(&[], &[1]);
        first.extend(&[1, 2]);
        assert_eq!(first.ids(), [1, 2]);
        let mut p = Proposal::default();
        p.replace(&[1, 2], &[1, 2, 3]);
        p.extend(&[3, 4]);
        assert_eq!(p.ids(), [1, 2, 3, 4]);
    }

    #[test]
    fn delayed_tokens_can_span_chunks() {
        let mut p = Proposal::default();
        p.replace(&[1, 2], &[7, 2, 3, 4]);
        p.extend(&[]);
        p.extend(&[3]);
        p.extend(&[4, 5]);
        assert_eq!(p.ids(), [7, 2, 3, 4, 5]);
    }

    #[test]
    fn keep_genuine_repetitions() {
        let mut p = Proposal::default();
        p.replace(&[1, 2], &[1, 2]);
        p.extend(&[2, 3]);
        assert_eq!(p.ids(), [1, 2, 2, 3]);
        p.replace(&[1], &[1, 2]);
        p.extend(&[2, 2, 3]);
        assert_eq!(p.ids(), [1, 2, 2, 3]);
    }

    #[test]
    fn mismatches_and_new_corrections_end_the_overlap() {
        let mut p = Proposal::default();
        p.replace(&[1], &[1, 2, 3]);
        p.extend(&[2, 4, 3]);
        assert_eq!(p.ids(), [1, 2, 3, 4, 3]);
        p.replace(&[4], &[4, 5]);
        p.replace(&[4, 5], &[4, 5]);
        p.extend(&[5]);
        assert_eq!(p.ids(), [4, 5, 5]);
    }
}
