//! Limits on the session's activation checkpoints and replay attention.
pub(super) const MAX_ROWS: usize = 160;

pub(super) fn feasible(rows: usize, targets: &[u32]) -> bool {
    // Repeated adjacent labels need a blank frame between them.
    let required = targets.len() + targets.windows(2).filter(|p| p[0] == p[1]).count();
    !targets.is_empty()
        && rows <= MAX_ROWS
        && required <= rows
        && targets.iter().all(|&t| (1..16384).contains(&t))
}

pub(super) fn mask(rows: usize, chunk: usize, history: usize) -> Vec<f32> {
    (0..rows * rows)
        .map(|i| {
            let start = i / rows / chunk * chunk;
            if (start.saturating_sub(history)..start + chunk).contains(&(i % rows)) {
                0.
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_labels_and_limits() {
        assert!(!feasible(2, &[7, 7]));
        assert!(feasible(3, &[7, 7]));
        assert!(feasible(MAX_ROWS, &[1, 16383]));
        assert!(!feasible(MAX_ROWS + 1, &[1]));
        for ids in [&[][..], &[0], &[16384]] {
            assert!(!feasible(4, ids));
        }
    }
    #[test]
    fn same_chunk_and_bounded_past_only() {
        let m = mask(19, 4, 12);
        for (i, row) in m.chunks(19).enumerate() {
            for (j, &v) in row.iter().enumerate() {
                let visible = j / 4 <= i / 4 && j / 4 + 3 >= i / 4;
                assert_eq!(v, if visible { 0. } else { f32::NEG_INFINITY });
            }
        }
    }
}
