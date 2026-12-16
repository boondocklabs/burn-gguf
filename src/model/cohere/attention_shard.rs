//! Independent execution of contiguous grouped-query attention heads.
use anyhow::{Result, ensure};
use burn::tensor::{DType, Tensor};
use std::ops::Range;

/// Head ranges use the model's global numbering. Each query group and its entire
/// visible KV history live together on one worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionShard {
    queries: Range<usize>,
    kv: Range<usize>,
}

impl AttentionShard {
    pub fn partition(query_heads: usize, kv_heads: usize, workers: usize) -> Result<Vec<Self>> {
        ensure!(
            kv_heads > 0 && query_heads >= kv_heads && query_heads.is_multiple_of(kv_heads),
            "each KV head must serve an equal, positive number of query heads"
        );
        ensure!(workers > 0, "attention needs at least one worker");
        let count = workers.min(kv_heads);
        let group = query_heads / kv_heads;
        let mut start = 0;
        Ok((0..count)
            .map(|worker| {
                let end = start + kv_heads / count + usize::from(worker < kv_heads % count);
                let shard = Self {
                    queries: start * group..end * group,
                    kv: start..end,
                };
                start = end;
                shard
            })
            .collect())
    }

    pub fn query_heads(&self) -> Range<usize> {
        self.queries.clone()
    }
    pub fn kv_heads(&self) -> Range<usize> {
        self.kv.clone()
    }

    /// Q is [batch, rows, local query heads * dim]. K and V are local ring
    /// caches [batch, local KV heads, capacity, dim]. Positions are absolute.
    /// The result contains only this shard's finished query heads.
    pub fn forward(
        &self,
        q: Tensor<3>,
        k: Tensor<4>,
        v: Tensor<4>,
        position: usize,
        key_start: usize,
        keys: usize,
        window: usize,
    ) -> Result<Tensor<3>> {
        let [batch, rows, width] = q.dims();
        let [kb, kv, capacity, dim] = k.dims();
        ensure!(
            v.dims() == k.dims()
                && batch == kb
                && kv == self.kv.len()
                && dim.checked_mul(self.queries.len()) == Some(width),
            "invalid local attention shape"
        );
        ensure!(
            batch > 0 && rows > 0 && matches!(dim, 64 | 128 | 256),
            "unsupported attention dimensions"
        );
        ensure!(
            q.device() == k.device()
                && k.device() == v.device()
                && q.dtype() == DType::F32
                && matches!(k.dtype(), DType::F32 | DType::F16)
                && k.dtype() == v.dtype(),
            "incompatible attention tensors"
        );
        ensure!(
            keys > 0
                && keys <= capacity
                && key_start <= position
                && key_start.checked_add(keys).is_some()
                && position.checked_add(rows).is_some(),
            "invalid attention cache span"
        );
        Ok(crate::kernel::attention::gqa_batched(
            q,
            k,
            v,
            self.queries.len(),
            kv,
            dim,
            position,
            key_start,
            window,
            keys,
        ))
    }
}
