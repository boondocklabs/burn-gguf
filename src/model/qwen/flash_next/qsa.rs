use super::{Linear, Weights, rms, row};
use crate::{kernel::attention, model::qwen::qwen35::kernel as qwen35_kernel};
use anyhow::Result;
use burn::tensor::{Device, Int, Tensor, TensorData, activation};

const HEADS: usize = 4;
const DIM: usize = 128;
const BLOCK: usize = 4;
const TOP_BLOCKS: usize = 512;
const SELECTED: usize = TOP_BLOCKS * BLOCK + BLOCK - 1;
const ROTARY: usize = 64;
const BASE: f64 = 1e7;
pub(super) const DENSE_PREFIX: usize = (TOP_BLOCKS + 1) * BLOCK - 1;

fn selected_blocks(scores: &[f32], end: usize) -> Vec<usize> {
    let complete = end / BLOCK;
    let mut blocks: Vec<_> = (0..complete).collect();
    if complete > TOP_BLOCKS {
        blocks.select_nth_unstable_by(TOP_BLOCKS, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
        });
        blocks.truncate(TOP_BLOCKS);
        blocks.sort_unstable();
    }
    blocks
}

fn select(scores: &[f32], end: usize) -> Vec<i32> {
    let complete = end / BLOCK;
    let mut tokens = Vec::with_capacity(SELECTED);
    for block in selected_blocks(scores, end) {
        let start = block * BLOCK;
        tokens.extend((start..start + BLOCK).map(|i| i as i32));
    }
    // The final incomplete block is attended to without indexing.
    tokens.extend((complete * BLOCK..end).map(|i| i as i32));
    tokens
}

#[derive(Clone, Default)]
pub(super) struct Cache {
    banks: Option<Tensor<2>>,
    tail: Option<Tensor<2>>,
}

pub(super) struct Indexer {
    qk: Linear,
    query_norm: Tensor<2>,
    key_norm: Tensor<2>,
}

impl Indexer {
    pub(super) fn load(weights: &Weights, prefix: &str, device: &Device) -> Result<Self> {
        let norm = |name: &str| -> Result<_> {
            Ok(row(weights.values(&format!("{prefix}.{name}.weight"))?, device) + 1.)
        };
        Ok(Self {
            qk: Linear::load(weights, &format!("{prefix}.index_qk_proj.weight"), device)?,
            query_norm: norm("q_layernorm")?,
            key_norm: norm("k_layernorm")?,
        })
    }

    pub(super) fn append(&self, x: Tensor<2>, position: usize, cache: &mut Cache) -> Tensor<2> {
        let [seq, _] = x.dims();
        let projected = self.qk.apply(x);
        let query = projected.clone().slice([0..seq, 0..HEADS * DIM]);
        let keys = projected.slice([0..seq, HEADS * DIM..(HEADS + 1) * DIM]);
        self.append_keys(keys, position, cache);
        query
    }

    pub(super) fn project_keys(&self, x: Tensor<2>) -> Tensor<2> {
        self.qk
            .apply(x)
            .slice([0..1, HEADS * DIM..(HEADS + 1) * DIM])
    }

    pub(super) fn append_keys(&self, keys: Tensor<2>, position: usize, cache: &mut Cache) {
        let keys = match cache.tail.take() {
            Some(tail) => Tensor::cat(vec![tail, keys], 0),
            None => keys,
        };
        let count = keys.dims()[0];
        let complete = count / BLOCK;
        if count % BLOCK != 0 {
            cache.tail = Some(keys.clone().slice([complete * BLOCK..count, 0..DIM]));
        }
        if complete > 0 {
            let pooled = keys
                .slice([0..complete * BLOCK, 0..DIM])
                .reshape([complete, BLOCK, DIM])
                .mean_dim(1)
                .reshape([complete, DIM]);
            let pooled = rms(pooled, &self.key_norm).reshape([1, complete, DIM]);
            let pooled = qwen35_kernel::rope_strided(
                pooled,
                1,
                DIM,
                ROTARY,
                position / BLOCK * BLOCK,
                BLOCK,
                BASE,
            )
            .reshape([complete, DIM]);
            cache.banks = Some(match cache.banks.take() {
                Some(previous) => Tensor::cat(vec![previous, pooled], 0),
                None => pooled,
            });
        }
    }

    pub(super) fn attend(
        &self,
        cache: &Cache,
        index_query: Tensor<2>,
        query: Tensor<3>,
        key: Tensor<4>,
        value: Tensor<4>,
        position: usize,
    ) -> Result<Tensor<3>> {
        let [_, seq, width] = query.dims();
        let [_, kv_heads, _, dim] = key.dims();
        let device = query.device();
        let index_query = qwen35_kernel::rope(
            rms(index_query.reshape([seq * HEADS, DIM]), &self.query_norm).reshape([
                1,
                seq,
                HEADS * DIM,
            ]),
            HEADS,
            DIM,
            ROTARY,
            position,
            BASE,
        )
        .reshape([seq * HEADS, DIM]);
        let banks = cache.banks.as_ref().expect("complete QSA blocks");
        let blocks = banks.dims()[0];
        let scores = activation::relu(index_query.matmul(banks.clone().transpose()))
            .reshape([seq, HEADS, blocks])
            .sum_dim(1)
            .reshape([seq, blocks]);
        // The optional indexed kernel specializes Flash-Next’s 24 query heads.
        if width == 24 * 256 && seq > 1 && crate::kernel::attention::supports_gqa(&device, 256) {
            static INDEXED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *INDEXED
                .get_or_init(|| std::env::var("BURN_GGUF_FLASH_INDEXED_QSA").as_deref() == Ok("1"))
            {
                static GPU_SELECT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let indices = if super::select_device::supported(&device)
                    && *GPU_SELECT.get_or_init(|| {
                        std::env::var("BURN_GGUF_FLASH_DEVICE_PREFILL_QSA").as_deref() == Ok("1")
                    }) {
                    super::select_device::select_blocks(scores, position)
                } else {
                    let scores = scores.try_into_data()?;
                    let mut ids = Vec::with_capacity(seq * TOP_BLOCKS);
                    for (row, scores) in scores.as_slice::<f32>()?.chunks_exact(blocks).enumerate()
                    {
                        ids.extend(
                            selected_blocks(scores, position + row + 1)
                                .into_iter()
                                .map(|id| id as i32),
                        );
                    }
                    Tensor::from_data(TensorData::new(ids, [seq, TOP_BLOCKS]), &device)
                };
                return Ok(attention::qsa_indexed(query, key, value, indices, position));
            }
        }
        let attend = |query, indices: Tensor<1, Int>| {
            let count = indices.dims()[0];
            attention::gqa(
                query,
                key.clone().select(2, indices.clone()),
                value.clone().select(2, indices),
                width / dim,
                kv_heads,
                dim,
                count - 1,
                0,
                0,
                count,
            )
        };
        if seq == 1
            && blocks == (position + 1) / BLOCK
            && (TOP_BLOCKS + 1..=1024).contains(&blocks)
            && crate::kernel::attention::supports_gqa(&device, 256)
        {
            static DEVICE_SELECT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if super::select_device::supported(&device)
                && *DEVICE_SELECT.get_or_init(|| {
                    std::env::var("BURN_GGUF_FLASH_DEVICE_QSA").as_deref() == Ok("1")
                })
            {
                return Ok(attend(
                    query,
                    super::select_device::select(scores, position + 1),
                ));
            }
        }
        let scores = scores.try_into_data()?;
        let mut output = Vec::with_capacity(seq);
        for (row, scores) in scores.as_slice::<f32>()?.chunks_exact(blocks).enumerate() {
            let indices = select(scores, position + row + 1);
            let count = indices.len();
            let indices = Tensor::<1, Int>::from_data(TensorData::new(indices, [count]), &device);
            output.push(attend(
                query.clone().slice([0..1, row..row + 1, 0..width]),
                indices,
            ));
        }
        Ok(Tensor::cat(output, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_selection_ignores_future_blocks_and_keeps_the_visible_tail() {
        let scores: Vec<_> = (0..TOP_BLOCKS + 6).map(|i| i as f32).collect();
        for end in DENSE_PREFIX + 1..DENSE_PREFIX + 6 {
            let expected = ((end / BLOCK - TOP_BLOCKS) * BLOCK..end)
                .map(|i| i as i32)
                .collect::<Vec<_>>();
            assert_eq!(select(&scores, end), expected);
        }
    }

    #[test]
    #[ignore = "requires CubeCL GQA"]
    fn indexed_qsa_matches_gathered_gqa_bits() {
        let device = Device::default();
        let data = |len: usize, mut seed: u32| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    (seed as i32 as f32) * (1.0 / 2147483648.0)
                })
                .collect()
        };
        for (position, seq, capacity) in [(2051, 5, 4096), (8192, 32, 8300)] {
            let width = 24 * 256;
            let query = Tensor::<3>::from_data(
                TensorData::new(data(seq * (width + 2), 23), [1, seq, width + 2]),
                &device,
            )
            .slice([0..1, 0..seq, 1..width + 1]);
            let cache = |seed| {
                Tensor::<4>::from_data(
                    TensorData::new(data(2 * capacity * 256, seed), [1, 2, capacity, 256]),
                    &device,
                )
            };
            let (key, value) = (cache(37), cache(43));
            let mut reference = Vec::new();
            let mut packed = Vec::with_capacity(seq * TOP_BLOCKS);
            for s in 0..seq {
                let end = position + s + 1;
                let scores = data((position + seq) / BLOCK, s as u32 + 9);
                packed.extend(
                    selected_blocks(&scores, end)
                        .into_iter()
                        .map(|id| id as i32),
                );
                let tokens = select(&scores, end);
                let count = tokens.len();
                let indices: Tensor<1, Int> =
                    Tensor::from_data(TensorData::new(tokens, [count]), &device);
                reference.push(attention::gqa(
                    query.clone().slice([0..1, s..s + 1, 0..width]),
                    key.clone().select(2, indices.clone()),
                    value.clone().select(2, indices),
                    24,
                    2,
                    256,
                    count - 1,
                    0,
                    0,
                    count,
                ));
            }
            let indices =
                Tensor::<2, Int>::from_data(TensorData::new(packed, [seq, TOP_BLOCKS]), &device);
            let actual = attention::qsa_indexed(query, key, value, indices, position).into_data();
            let expected = Tensor::cat(reference, 1).into_data();
            let actual = actual.as_slice::<f32>().unwrap();
            let expected = expected.as_slice::<f32>().unwrap();
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                assert!(b.is_finite());
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "position={position} row={} channel={}",
                    i / width,
                    i % width
                );
            }
        }
    }
}
