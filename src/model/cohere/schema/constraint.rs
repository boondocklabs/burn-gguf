//! Language-independent incremental constraints for graph and speculative decoding.
use super::*;
use std::borrow::Cow;

// A counted domain has vocabulary capacity plus a device length word.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn project_row(
    head: &crate::PackedWeight,
    scale: f64,
    vocab: usize,
    hidden: Tensor<2>,
    ids: Option<Tensor<1, Int>>,
    compact: bool,
) -> Result<Tensor<1>> {
    use burn::tensor::IndexingUpdateOp;
    let Some(ids) = ids else {
        return Ok((head.matmul(hidden, 0) * scale).reshape([vocab]));
    };
    let n = ids.dims()[0];
    if compact && n == vocab + 1 {
        ensure!(
            ids.device() == hidden.device() && head.shape()[1] == vocab,
            "invalid counted domain"
        );
        let values = head
            .counted_vocabulary(hidden, ids)
            .context("unsupported packed counted projection")?;
        return Ok(if scale == 1.0 { values } else { values * scale });
    }
    ensure!(
        n <= vocab && ids.device() == hidden.device(),
        "invalid indexed domain"
    );
    let device = hidden.device();
    let empty = || Tensor::<1>::full([vocab], f32::NEG_INFINITY, &device);
    if n == 0 {
        return Ok(empty());
    }
    let values = if n == 1 {
        Tensor::<1>::zeros([1], &device)
    } else {
        (head.vocabulary_rows(hidden, ids.clone().reshape([1, n])) * scale).reshape([n])
    };
    if compact && n < vocab {
        return Ok(values);
    }
    Ok(empty().scatter(0, ids, values, IndexingUpdateOp::Assign))
}

pub trait ConstraintCursor {
    /// False permits reusing screened draft bytes without another state update.
    fn enabled(&self) -> bool {
        true
    }
    fn counters(&self) -> (usize, usize) {
        (0, 0)
    }
}

/// An immutable grammar snapshot. Each request gets its own cursor.
/// A successful selection appends exactly the accepted bytes. A stop
/// returns None. Rejected candidates must not mutate committed state.
pub trait TokenConstraint {
    type Cursor: ConstraintCursor;
    fn cursor(&self, device: &Device) -> Result<Self::Cursor>;
    fn stops(&self) -> &HashSet<u32>;
    fn piece(&self, id: u32) -> Option<&[u8]>;
    fn select(
        &self,
        cursor: &mut Self::Cursor,
        bytes: &mut Vec<u8>,
        rejected: &mut usize,
        winner: Option<u32>,
        scores: impl FnOnce() -> Result<Vec<f32>>,
    ) -> Result<Option<u32>>;
    /// Dense rows are consumed synchronously before the next verifier replay.
    /// Opting in bypasses the unrestricted target argmax and draft fast path.
    fn device_selection(&self) -> bool {
        false
    }
    /// DSpark can stop the verifier graph at normalized hidden states.
    /// Each reachable row then uses the domain of its committed prefix.
    fn indexed_projection(&self) -> bool {
        false
    }
    /// Opt into scores in projection_ids order for nonempty proper subsets.
    /// The selector must retain the current device IDs through selection.
    /// Empty and full domains still use vocabulary-shaped scores.
    /// With V+1 IDs, the last word holds a device count. The selector reads
    /// only that prefix of the V compact scores, even for empty or full sets.
    fn compact_projection(&self) -> bool {
        false
    }
    /// None requests a dense projection. Some contains unique in-range
    /// vocabulary IDs on the verifier device, including empty/forced sets.
    /// select_device must apply the same domain when committing.
    fn projection_ids(&self, _cursor: &mut Self::Cursor) -> Result<Option<Tensor<1, Int>>> {
        bail!("missing device projection domain")
    }
    fn select_device(
        &self,
        _cursor: &mut Self::Cursor,
        _bytes: &mut Vec<u8>,
        _rejected: &mut usize,
        _scores: Tensor<1>,
    ) -> Result<Option<u32>> {
        bail!("missing device constraint selector")
    }
    /// Collect request totals only after the last target selection.
    fn finish_projection(&self, _cursor: &Self::Cursor) -> Result<()> {
        Ok(())
    }
    /// Maximum number of committed tokens that can be discarded on a stop.
    /// Nonzero reserves space in both rings and opts into packet previews.
    fn rewind_capacity(&self) -> usize {
        0
    }
    /// Advance a private branch. Never change the committed cursor here.
    fn preview(&self, _cursor: &mut Self::Cursor, draft: &[u32]) -> Result<usize> {
        Ok(draft.len())
    }
    /// On a retry the cursor and bytes must already reflect the retained prefix.
    fn take_rewind(&self, _cursor: &mut Self::Cursor) -> Option<usize> {
        None
    }
    fn screen<'a>(&'a self, _prefix: &[u8], _draft: &[u32]) -> Vec<&'a [u8]> {
        vec![]
    }
    fn has_references(&self) -> bool {
        false
    }
    fn choices(&self, _prefix: &[u8]) -> Option<Cow<'_, Choices>> {
        None
    }
}
pub trait ProjectionPlanner: TokenConstraint {
    // Include a final correction/bonus row. A draft outside a closed
    // subset cannot be accepted, so no later prefix is reachable.
    fn plan(&self, bytes: &[u8], draft: &[u32]) -> ReferencePlan<'_> {
        let mut prefix = bytes.to_vec();
        let mut rows = Vec::with_capacity(draft.len() + 1);
        for &id in draft {
            let choices = self.choices(&prefix);
            let invalid = choices
                .as_ref()
                .is_some_and(|r| r.legal.binary_search(&id).is_err());
            rows.push(choices);
            if invalid {
                return ReferencePlan(rows);
            }
            let Some(piece) = self.piece(id) else {
                return ReferencePlan(rows);
            };
            prefix.extend_from_slice(piece);
        }
        rows.push(self.choices(&prefix));
        ReferencePlan(rows)
    }

    // Stop an adaptive packet at the anchor that enters a closed slot.
    // The next logit row must be projected from its typed candidate set.
    fn before_reference(&self, bytes: &[u8], draft: &[u32]) -> usize {
        if !self.has_references() {
            return draft.len();
        }
        let mut prefix = bytes.to_vec();
        for (i, id) in draft.iter().enumerate() {
            let Some(piece) = self.piece(*id) else {
                break;
            };
            prefix.extend_from_slice(piece);
            if self.choices(&prefix).is_some() {
                return i;
            }
        }
        draft.len()
    }
}
impl<C: TokenConstraint> ProjectionPlanner for C {}
#[derive(Default, Debug, Clone, Copy)]
pub struct ProjectionStats {
    /// Typed positions scored, including discarded speculative rows.
    pub positions: usize,
    /// Verifier calls containing more than one typed position.
    pub multi: usize,
    /// Verifier calls combining open and typed positions.
    pub mixed: usize,
    /// Actual vocabulary rows scored at these positions.
    pub rows: usize,
    /// Rows legal for the spelling but excluded by type.
    pub excluded: usize,
    /// Measurable only in the full-projection control.
    pub rejected_winners: usize,
    pub wrong: [Option<(u32, usize)>; 8],
}

#[derive(Clone)]
pub struct Choices {
    pub(super) all: Vec<u32>,
    pub(super) legal: Vec<u32>,
    pub(super) full: bool,
    pub(super) module: usize,
}

impl Choices {
    /// Candidate IDs must be sorted, unique and nonempty. The full set
    /// includes alternatives excluded by the adapter for parity profiling.
    pub fn new(legal: Vec<u32>, all: Vec<u32>) -> Result<Self> {
        ensure!(
            !legal.is_empty()
                && legal.windows(2).all(|w| w[0] < w[1])
                && all.windows(2).all(|w| w[0] < w[1])
                && legal.iter().all(|id| all.binary_search(id).is_ok()),
            "invalid projection subset"
        );
        Ok(Self {
            legal,
            all,
            full: false,
            module: 0,
        })
    }
    pub fn legal(&self) -> &[u32] {
        &self.legal
    }
    pub fn all(&self) -> &[u32] {
        &self.all
    }
    pub fn full_projection(&mut self, group: usize) {
        self.full = true;
        self.module = group;
    }
    pub fn mode(&self) -> Option<usize> {
        self.full.then_some(self.module)
    }
}
pub struct ReferencePlan<'a>(pub(super) Vec<Option<Cow<'a, Choices>>>);

impl ReferencePlan<'_> {
    pub fn row(&self, i: usize) -> Option<&Choices> {
        self.0.get(i)?.as_deref()
    }
    pub fn proposals(&self) -> usize {
        self.0.len() - 1
    }

    pub fn active(&self, start: usize, count: usize) -> bool {
        self.0[start..start + count].iter().any(Option::is_some)
    }
}
pub struct ConstrainedOutput {
    pub source: String,
    pub ids: Vec<u32>,
    pub rejected: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_subset_contract() {
        for (legal, all) in [
            (vec![], vec![]),
            (vec![1], vec![2]),
            (vec![1, 1], vec![1]),
            (vec![1], vec![2, 1]),
        ] {
            assert!(Choices::new(legal, all).is_err());
        }
        let subset = Choices::new(vec![2], vec![1, 2]).unwrap();
        assert_eq!(subset.legal(), [2]);
    }
}
