use super::{NorthCache, NorthConfig, NorthMiniCode, NorthMoe, RotaryCache};
use crate::{GgufLoader, Model, model::ModelInfo};
use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, IntDType, Tensor, TensorData, Transaction};
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct NorthRoutedTiming {
    /// Host time in routing and its synchronized input/ID/weight readback.
    pub route_readback: Duration,
    /// Host time building and submitting the attention branch.
    pub attention_submit: Duration,
    pub calls: usize,
}

/// North with embeddings, attention, routers, dense prefix, and tied output on
/// this device. A caller supplies the weighted sum of routed FFN experts.
pub type AttentionDispatch = dyn Fn(
    usize,
    Tensor<3>,
    Tensor<4>,
    Tensor<4>,
    usize,
    usize,
    usize,
    usize,
    u64,
    u64,
) -> Result<Tensor<3>>;

/// Layer-local exchange for contiguous, equal-length row owners. Incoming
/// segments are in causal order and contain the cache's native post-RoPE bytes.
pub trait NorthKvExchange {
    fn prefix(&mut self, layer: usize) -> Result<Vec<Vec<u8>>>;
    fn publish(&mut self, layer: usize, kv: Vec<u8>) -> Result<()>;
    fn has_successor(&self) -> bool;
}

pub struct RoutedNorth {
    attention_dispatch: Option<Box<AttentionDispatch>>,
    model: NorthMiniCode,
    device: Device,
}

impl RoutedNorth {
    pub fn set_attention_dispatch(&mut self, dispatch: Box<AttentionDispatch>) {
        self.attention_dispatch = Some(dispatch);
    }

    pub fn load(loader: &GgufLoader, device: &Device) -> Result<Self> {
        let mut model = NorthMiniCode::try_new(NorthConfig::from_gguf(loader)?, device)?;
        model.load_weights(loader, device, false, true)?;
        Ok(Self {
            attention_dispatch: None,
            model,
            device: device.clone(),
        })
    }

    /// Load the dense prefix and first routed layers. The caller supplies input embeddings.
    pub fn load_prefix(loader: &GgufLoader, device: &Device, routed_layers: usize) -> Result<Self> {
        let mut cfg = NorthConfig::from_gguf(loader)?;
        let end = cfg
            .leading_dense_layers
            .checked_add(routed_layers)
            .context("prefix layer overflow")?;
        ensure!(
            routed_layers > 0 && end < cfg.num_layers,
            "invalid North prefix length"
        );
        cfg.num_layers = end;
        let mut model = NorthMiniCode::try_new(cfg, device)?;
        model.load_weights(loader, device, false, false)?;
        Ok(Self {
            attention_dispatch: None,
            model,
            device: device.clone(),
        })
    }
    /// Run all attention projections and the causal cache append per query tile.
    /// Zero keeps the ordinary full-chunk path. Single-row decode uses the same cache.
    pub fn set_prefill_attention_tile_rows(&mut self, rows: usize) {
        for layer in &mut self.model.layers {
            layer.attn.prefill_tile_rows = rows;
        }
    }

    /// Transfer the original chronological KV representation for a completed owner span.
    pub fn export_owner_kv(
        &self,
        cache: &NorthCache,
        layer: usize,
        first: usize,
    ) -> Result<Vec<u8>> {
        let block = self
            .model
            .layers
            .get(layer)
            .context("invalid owner layer")?;
        let state = cache
            .layers
            .get(layer)
            .and_then(Option::as_ref)
            .context("missing owner KV")?;
        let (k, v) = block.attn.export_prefill_kv(state, first)?;
        let mut bytes = k.try_into_data()?.as_bytes().to_vec();
        bytes.extend_from_slice(v.try_into_data()?.as_bytes());
        Ok(bytes)
    }

    /// Install a complete prefix atomically. No projection or rotary transform is repeated.
    pub fn import_owner_prefix(&self, rows: usize, layers: Vec<Vec<u8>>) -> Result<NorthCache> {
        ensure!(
            rows > 0 && rows <= self.model.context && layers.len() == self.layer_count(),
            "invalid owner prefix geometry"
        );
        let mut cache = self.new_cache();
        for (i, bytes) in layers.into_iter().enumerate() {
            self.append_owner_layer(&mut cache.layers[i], i, 0, rows, &bytes)?;
        }
        cache.position = rows;
        Ok(cache)
    }

    fn append_owner_layer(
        &self,
        state: &mut Option<super::AttentionCache>,
        layer: usize,
        position: usize,
        rows: usize,
        bytes: &[u8],
    ) -> Result<()> {
        use burn::tensor::{DType, FloatDType};
        let block = &self.model.layers[layer];
        let a = &block.attn;
        let dtype = if a.kv_cache_f16 {
            DType::F16
        } else {
            DType::F32
        };
        let float = if a.kv_cache_f16 {
            FloatDType::F16
        } else {
            FloatDType::F32
        };
        let len = rows
            .checked_mul(a.num_kv_heads)
            .and_then(|n| n.checked_mul(a.head_dim))
            .and_then(|n| n.checked_mul(dtype.size()))
            .context("owner KV size overflow")?;
        ensure!(
            Some(bytes.len()) == len.checked_mul(2),
            "invalid owner KV bytes"
        );
        let tensor = |v: &[u8]| {
            Tensor::<4>::from_data(
                TensorData::from_bytes_vec(
                    v.to_vec(),
                    [1, a.num_kv_heads, rows, a.head_dim],
                    dtype,
                ),
                &self.device,
            )
            .cast(float)
        };
        a.append_prefill_kv(
            state,
            position,
            tensor(&bytes[..len]),
            tensor(&bytes[len..]),
        )
    }

    pub fn layer_count(&self) -> usize {
        self.model.layers.len()
    }

    pub fn info(&self) -> ModelInfo {
        self.model.model_info()
    }

    pub fn new_cache(&self) -> NorthCache {
        self.model.new_cache()
    }

    /// Local stock reference using the ordinary North block and resident routed
    /// kernels, with only one layer's complete expert matrices in VRAM at once.
    pub fn forward_stock_streamed(
        &self,
        loader: &GgufLoader,
        tokens: &[u32],
        cache: &mut NorthCache,
        logits: bool,
    ) -> Result<Option<Tensor<3>>> {
        let ids = self.input(tokens, cache)?;
        let mut hidden = self.model.tok_embeddings.forward(ids);
        let mut rotary = RotaryCache::default();
        let mut next = cache.clone();
        for (i, (block, state)) in self.model.layers.iter().zip(&mut next.layers).enumerate() {
            let mut block = block.clone();
            if let Some(moe) = &mut block.moe {
                moe.load_experts_from_gguf(loader, i, &self.device, self.model.q8_activations)?;
            }
            hidden = block.forward_cached(hidden, &self.device, next.position, state, &mut rotary);
            drop(block);
            self.device.sync()?;
        }
        let output = logits.then(|| self.model.last_logits(hidden));
        next.position += tokens.len();
        *cache = next;
        Ok(output)
    }

    fn input(&self, tokens: &[u32], cache: &NorthCache) -> Result<Tensor<2, burn::tensor::Int>> {
        ensure!(
            cache.layers.len() == self.model.layers.len(),
            "North cache layer count mismatch"
        );
        ensure!(
            tokens.iter().all(|&t| (t as usize) < self.model.vocab),
            "invalid North token"
        );
        let ids = crate::model::decoder::tokens(tokens, &self.device)?;
        crate::model::decoder::validate_chunk(&ids, cache.position, self.model.context)?;
        Ok(ids)
    }

    /// Append one chunk. Each routed layer calls `expert_sum` once, with its
    /// normalized FP32 inputs and North's selected (expert, weight) per row.
    /// The cache is committed after the final successful expert reply.
    pub fn forward_routed(
        &self,
        tokens: &[u32],
        cache: &mut NorthCache,
        logits: bool,
        mut expert_sum: impl FnMut(usize, TensorData, &[Vec<(usize, f32)>]) -> Result<Tensor<2>>,
    ) -> Result<Option<Tensor<3>>> {
        self.forward_routed_with_work(tokens, cache, logits, false, None, |layer, x, routes, _| {
            expert_sum(layer, x, routes)
        })
    }

    /// In overlap mode the caller must invoke the supplied attention work once
    /// while its expert requests are outstanding. Both branches read the same
    /// normalized residual. Only their final weighted expert sum is remote.
    pub fn forward_routed_with_work(
        &self,
        tokens: &[u32],
        cache: &mut NorthCache,
        logits: bool,
        overlap: bool,
        timing: Option<&mut NorthRoutedTiming>,
        expert_sum: impl FnMut(
            usize,
            TensorData,
            &[Vec<(usize, f32)>],
            Option<&mut dyn FnMut() -> Result<()>>,
        ) -> Result<Tensor<2>>,
    ) -> Result<Option<Tensor<3>>> {
        self.forward_routed_with_logit_rows(
            tokens,
            cache,
            usize::from(logits),
            overlap,
            timing,
            expert_sum,
        )
    }

    /// Return logits for the requested number of trailing rows in this append.
    pub fn forward_routed_with_logit_rows(
        &self,
        tokens: &[u32],
        cache: &mut NorthCache,
        logit_rows: usize,
        overlap: bool,
        timing: Option<&mut NorthRoutedTiming>,
        expert_sum: impl FnMut(
            usize,
            TensorData,
            &[Vec<(usize, f32)>],
            Option<&mut dyn FnMut() -> Result<()>>,
        ) -> Result<Tensor<2>>,
    ) -> Result<Option<Tensor<3>>> {
        self.forward_owner_rows(tokens, cache, logit_rows, overlap, None, timing, expert_sum)
    }

    pub fn forward_owner_rows(
        &self,
        tokens: &[u32],
        cache: &mut NorthCache,
        logit_rows: usize,
        overlap: bool,
        exchange: Option<&mut dyn NorthKvExchange>,
        timing: Option<&mut NorthRoutedTiming>,
        expert_sum: impl FnMut(
            usize,
            TensorData,
            &[Vec<(usize, f32)>],
            Option<&mut dyn FnMut() -> Result<()>>,
        ) -> Result<Tensor<2>>,
    ) -> Result<Option<Tensor<3>>> {
        self.forward_layer_range(
            tokens,
            cache,
            logit_rows,
            overlap,
            0..self.layer_count(),
            None,
            false,
            exchange,
            timing,
            expert_sum,
        )
    }

    pub fn forward_layer_range(
        &self,
        tokens: &[u32],
        cache: &mut NorthCache,
        logit_rows: usize,
        overlap: bool,
        range: std::ops::Range<usize>,
        residual: Option<Tensor<3>>,
        return_hidden: bool,
        mut exchange: Option<&mut dyn NorthKvExchange>,
        mut timing: Option<&mut NorthRoutedTiming>,
        mut expert_sum: impl FnMut(
            usize,
            TensorData,
            &[Vec<(usize, f32)>],
            Option<&mut dyn FnMut() -> Result<()>>,
        ) -> Result<Tensor<2>>,
    ) -> Result<Option<Tensor<3>>> {
        ensure!(
            logit_rows <= tokens.len(),
            "too many North logit rows requested"
        );
        let model = &self.model;
        ensure!(
            range.start < range.end && range.end <= self.layer_count(),
            "invalid North layer range"
        );
        let ids = self.input(tokens, cache)?;
        let mut hidden = match residual {
            Some(x) => {
                ensure!(
                    x.dims()
                        == [
                            1,
                            tokens.len(),
                            self.model.layers[0]
                                .attn
                                .q_proj
                                .weight
                                .as_ref()
                                .context("unloaded North Q")?
                                .desc
                                .columns
                        ]
                        && x.device() == self.device
                        && x.dtype() == burn::tensor::DType::F32,
                    "invalid North boundary residual"
                );
                x
            }
            None => {
                ensure!(range.start == 0, "missing North boundary residual");
                model.tok_embeddings.forward(ids)
            }
        };
        let mut next = cache.clone();
        let mut rotary = RotaryCache::default();
        for i in range {
            let layer = &model.layers[i];
            let state = &mut next.layers[i];
            if let Some(link) = exchange.as_deref_mut() {
                let prefix = link.prefix(i)?;
                ensure!(
                    prefix.len().checked_mul(tokens.len()) == Some(next.position),
                    "incomplete owner prefix"
                );
                for (rank, bytes) in prefix.into_iter().enumerate() {
                    self.append_owner_layer(state, i, rank * tokens.len(), tokens.len(), &bytes)?;
                }
            }
            let remote = |q, k, v, pos, start, keys, window, parent, generation| {
                self.attention_dispatch.as_ref().unwrap()(
                    i, q, k, v, pos, start, keys, window, parent, generation,
                )
            };
            let remote = self
                .attention_dispatch
                .as_ref()
                .map(|_| &remote as &dyn Fn(_, _, _, _, _, _, _, _, _) -> _);
            if let Some(moe) = &layer.moe {
                let norm = layer.input_norm.forward(hidden.clone());
                let measured = timing.is_some();
                let mut attention = None;
                let mut submit_time = Duration::ZERO;
                let mut work = || -> Result<()> {
                    ensure!(attention.is_none(), "duplicate North attention submission");
                    let start = measured.then(Instant::now);
                    attention = Some(layer.attn.forward_cached_dispatch(
                        norm.clone(),
                        &self.device,
                        next.position,
                        state,
                        &mut rotary,
                        remote,
                    )?);
                    if overlap {
                        // Queue pending Burn fusion operations without synchronizing the device.
                        self.device.flush()?;
                    }
                    if let Some(start) = start {
                        submit_time = start.elapsed();
                    }
                    Ok(())
                };
                if !overlap {
                    work()?;
                }
                let start = measured.then(Instant::now);
                let (activation, routes) = moe.host_routes(norm.clone())?;
                let readback = start.map(|s| s.elapsed());
                let output = expert_sum(i, activation, &routes, overlap.then_some(&mut work))?;
                let attention = attention.context("North attention branch was not submitted")?;
                if let (Some(timing), Some(readback)) = (timing.as_deref_mut(), readback) {
                    timing.route_readback += readback;
                    timing.attention_submit += submit_time;
                    timing.calls += 1;
                }
                ensure!(
                    output.dims() == [tokens.len(), moe.hidden_size]
                        && output.device() == self.device,
                    "invalid North expert sum at layer {i}"
                );
                hidden = hidden + output.reshape([1, tokens.len(), moe.hidden_size]) + attention;
            } else if remote.is_some() {
                let norm = layer.input_norm.forward(hidden.clone());
                let att = layer.attn.forward_cached_dispatch(
                    norm.clone(),
                    &self.device,
                    next.position,
                    state,
                    &mut rotary,
                    remote,
                )?;
                hidden = hidden
                    + layer
                        .dense
                        .as_ref()
                        .context("missing dense prefix")?
                        .forward(norm)
                    + att;
            } else {
                hidden =
                    layer.forward_cached(hidden, &self.device, next.position, state, &mut rotary);
            }
            if let Some(link) = exchange.as_deref_mut().filter(|e| e.has_successor()) {
                let (k, v) = layer.attn.export_prefill_kv(
                    state.as_ref().context("missing layer cache")?,
                    next.position,
                )?;
                let mut bytes = k.try_into_data()?.as_bytes().to_vec();
                bytes.extend_from_slice(v.try_into_data()?.as_bytes());
                link.publish(i, bytes)?;
            }
        }
        let output = (logit_rows != 0).then(|| {
            let [batch, rows, width] = hidden.dims();
            let tail = hidden
                .clone()
                .slice([0..batch, rows - logit_rows..rows, 0..width]);
            model.lm_head.forward(model.final_norm.forward(tail)) * model.logit_scale
        });
        next.position += tokens.len();
        *cache = next;
        Ok(if return_hidden { Some(hidden) } else { output })
    }
}

impl NorthMoe {
    fn host_routes(&self, x: Tensor<3>) -> Result<(TensorData, Vec<Vec<(usize, f32)>>)> {
        let [batch, seq, width] = x.dims();
        let (weights, ids) = self.routes(x.clone());
        let [data, ids, weights]: [TensorData; 3] = Transaction::default()
            .register(x.reshape([batch * seq, width]))
            .register(ids.cast(IntDType::I32))
            .register(weights)
            .try_execute()?
            .try_into()
            .ok()
            .context("incomplete North router readback")?;
        let ids = ids.as_slice::<i32>()?;
        let weights = weights.as_slice::<f32>()?;
        let experts = self
            .router
            .weight
            .as_ref()
            .context("unloaded North router")?
            .desc
            .rows;
        ensure!(
            ids.len() == batch * seq * self.top_k && weights.len() == ids.len(),
            "invalid North route shape"
        );
        ensure!(
            ids.iter().all(|&id| id >= 0 && (id as usize) < experts)
                && weights.iter().all(|w| w.is_finite()),
            "invalid North router output"
        );
        let routes = ids
            .chunks_exact(self.top_k)
            .zip(weights.chunks_exact(self.top_k))
            .map(|(ids, weights)| {
                ids.iter()
                    .zip(weights)
                    .map(|(&id, &w)| (id as usize, w))
                    .collect()
            })
            .collect();
        Ok((data, routes))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::{PackedWeight, loader::tests::f32_bytes, model::cohere::NorthConfig};
    use burn::tensor::Shape;

    #[test]
    #[ignore = "requires CUDA"]
    fn dense_prefix_and_external_moe_match_cached_stock_cuda() -> Result<()> {
        let device = Device::cuda(0);
        let cfg = NorthConfig {
            hidden_size: 32,
            vocab_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 16,
            intermediate_size: 16,
            prefix_dense_intermediate_size: 32,
            num_experts: 4,
            top_k: 2,
            leading_dense_layers: 1,
            sliding_pattern: vec![false, true],
            normalize_expert_weights: true,
            expert_weights_scale: 1.3,
            ..NorthConfig::default()
        };
        let make = |shape: &[usize], seed: u32| -> Result<PackedWeight> {
            let mut seed = seed;
            let values: Vec<_> = (0..shape.iter().product::<usize>())
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed as i32 as f32 * (0.125 / 2147483648_f32)
                })
                .collect();
            Ok(PackedWeight::from_gguf(
                &f32_bytes(&values),
                Shape::from(shape.to_vec()),
                0,
                &device,
            )?)
        };
        let mut stock = NorthMiniCode::new(cfg, &device);
        let emb = make(&[64, 32], 11)?;
        stock.tok_embeddings.load(emb.clone());
        stock.lm_head.load(emb);
        for (i, layer) in stock.layers.iter_mut().enumerate() {
            let s = i as u32 * 97;
            layer.attn.q_proj.load(make(&[32, 32], s + 17)?);
            layer.attn.k_proj.load(make(&[16, 32], s + 19)?);
            layer.attn.v_proj.load(make(&[16, 32], s + 31)?);
            layer.attn.o_proj.load(make(&[32, 32], s + 37)?);
        }
        let dense = stock.layers[0].dense.as_mut().unwrap();
        dense.gate.load(make(&[32, 32], 41)?);
        dense.up.load(make(&[32, 32], 43)?);
        dense.down.load(make(&[32, 32], 47)?);
        let moe = stock.layers[1].moe.as_mut().unwrap();
        moe.router.load(make(&[4, 32], 53)?);
        let gate = make(&[4, 16, 32], 59)?;
        let up = make(&[4, 16, 32], 61)?;
        let down = make(&[4, 32, 16], 67)?;
        moe.load_experts(gate.clone(), up.clone(), down.clone());
        let mut front = RoutedNorth {
            attention_dispatch: None,
            model: stock.clone(),
            device: device.clone(),
        };
        let m = front.model.layers[1].moe.as_mut().unwrap();
        (m.gate_exps, m.up_exps, m.down_exps) = (None, None, None);
        let mut stock_cache = stock.new_cache();
        let mut cache = front.new_cache();
        let mut overlap_cache = front.new_cache();
        let mut timing = NorthRoutedTiming::default();
        let mut calls = 0;
        for ids in [&[1u32, 3, 5][..], &[7u32][..]] {
            let local = stock.forward_cached(
                crate::model::decoder::tokens(ids, &device)?,
                &device,
                &mut stock_cache,
            );
            let before = cache.position;
            let failed = front.forward_routed(ids, &mut cache, true, |_, _, _| {
                anyhow::bail!("worker unavailable")
            });
            assert!(failed.is_err());
            assert_eq!(cache.position, before);
            let mut experts = |layer, data: TensorData, routes: &[Vec<(usize, f32)>]| {
                assert_eq!(layer, 1);
                calls += 1;
                let x = Tensor::<2>::from_data(data, &device);
                let mut rows = Vec::new();
                for (row, r) in routes.iter().enumerate() {
                    assert_eq!(r.len(), 2);
                    assert!((r.iter().map(|(_, w)| w).sum::<f32>() - 1.3).abs() < 2e-5);
                    let input = x.clone().slice([row..row + 1, 0..32]);
                    let mut parts = Vec::new();
                    for &(id, weight) in r {
                        let h = burn::tensor::activation::silu(gate.matmul(input.clone(), id))
                            * up.matmul(input.clone(), id);
                        parts.push(down.matmul(h, id) * weight);
                    }
                    rows.push(parts.remove(0) + parts.remove(0));
                }
                Ok(Tensor::cat(rows, 0))
            };
            let remote = front
                .forward_routed(ids, &mut cache, true, &mut experts)?
                .unwrap();
            let expect = local.try_into_data()?.try_to_vec::<f32>()?;
            let got = remote.try_into_data()?.try_to_vec::<f32>()?;
            let before = overlap_cache.position;
            let skipped = front.forward_routed_with_work(
                ids,
                &mut overlap_cache,
                true,
                true,
                None,
                |layer, data, routes, _| experts(layer, data, routes),
            );
            assert!(skipped.is_err());
            assert_eq!(overlap_cache.position, before);
            let overlapped = front
                .forward_routed_with_work(
                    ids,
                    &mut overlap_cache,
                    true,
                    true,
                    Some(&mut timing),
                    |layer, data, routes, work| {
                        work.context("missing attention callback")?()?;
                        experts(layer, data, routes)
                    },
                )?
                .unwrap()
                .try_into_data()?
                .try_to_vec::<f32>()?;
            assert_eq!(got, overlapped);
            assert_eq!(cache.position, overlap_cache.position);
            let argmax = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
            };
            let max_error = expect
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!(
                "north_fixture rows={} max_abs_logit={max_error} stock_token={} distributed_token={}",
                ids.len(),
                argmax(&expect),
                argmax(&got)
            );
            assert_eq!(argmax(&expect), argmax(&got));
            assert!(expect.iter().chain(&got).all(|x| x.is_finite()) && max_error < 2e-5);
            assert_eq!(cache.position, stock_cache.position);
        }
        assert_eq!(calls, 6);
        assert_eq!(timing.calls, 2);
        Ok(())
    }
}
