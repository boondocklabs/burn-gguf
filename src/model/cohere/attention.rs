use super::NorthConfig;
use crate::{
    kernel::attention::{self as kernels, RotaryCache, RotaryTable, attention_mask},
    model::training::Lora,
    packed::PackedLinear,
};
use burn::{
    module::Module,
    tensor::{Device, FloatDType, Int, Tensor, activation},
};

/// Per-request storage. Tensor ownership makes deferred appends safe: a shared
/// snapshot is copied before mutation by the backend operation.
#[derive(Clone, Debug)]
pub struct AttentionCache {
    dispatch_generation: u64,
    pub(crate) k: Tensor<4>,
    pub(crate) v: Tensor<4>,
    pub(crate) capacity: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) len: usize,
    pub(crate) graph_position: Option<Tensor<1, Int>>,
    pub(crate) graph_keys: usize,
    // Prefill into graph-owned storage uses in-place KV writes but normal
    // batched attention, with the chunk offset known at dispatch time.
    pub(super) graph_prefill: bool,
}
impl AttentionCache {
    fn prefix(tensor: Tensor<4>, len: usize) -> Tensor<4> {
        let [batch, heads, capacity, width] = tensor.dims();
        if len == capacity {
            tensor
        } else {
            tensor.slice([0..batch, 0..heads, 0..len, 0..width])
        }
    }

    fn empty(
        batch: usize,
        kv: usize,
        dim: usize,
        capacity: usize,
        position: usize,
        device: &Device,
        f16: bool,
    ) -> Self {
        Self {
            k: Tensor::<4>::zeros([batch, kv, capacity, dim], device).cast(if f16 {
                FloatDType::F16
            } else {
                FloatDType::F32
            }),
            v: Tensor::<4>::zeros([batch, kv, capacity, dim], device).cast(if f16 {
                FloatDType::F16
            } else {
                FloatDType::F32
            }),
            capacity,
            start: position,
            end: position,
            len: 0,
            dispatch_generation: 0,
            graph_position: None,
            graph_keys: 0,
            graph_prefill: false,
        }
    }
}

#[derive(Module, Debug)]
pub struct NorthAttention {
    pub q_proj: PackedLinear,
    pub k_proj: PackedLinear,
    pub v_proj: PackedLinear,
    pub o_proj: PackedLinear,
    pub(crate) q_lora: Option<Lora>,
    pub(crate) v_lora: Option<Lora>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub(crate) prefill_tile_rows: usize,
    use_rope: bool,
    rope_base: f64,
    window: usize,
    pub(crate) reference: bool,
    flash_prefill: bool,
    pub(crate) kv_cache_f16: bool,
}
impl NorthAttention {
    pub fn new(cfg: &NorthConfig, layer: usize, device: &Device) -> Self {
        let sliding = cfg
            .sliding_pattern
            .get(layer)
            .copied()
            .unwrap_or(layer % 4 != 0);
        Self {
            q_proj: PackedLinear::new(cfg.hidden_size, cfg.num_heads * cfg.head_dim),
            k_proj: PackedLinear::new(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim),
            v_proj: PackedLinear::new(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim),
            o_proj: PackedLinear::new(cfg.num_heads * cfg.head_dim, cfg.hidden_size),
            q_lora: None,
            v_lora: None,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            prefill_tile_rows: 0,
            use_rope: sliding || layer < cfg.leading_dense_layers,
            rope_base: cfg.rope_base,
            window: if sliding { cfg.sliding_window } else { 0 },
            kv_cache_f16: cfg.kv_cache_f16,
            reference: cfg.execution.reference_attention
                || !kernels::supports_gqa(device, cfg.head_dim),
            flash_prefill: cfg.execution.flash_prefill,
        }
    }

    pub(super) fn uses_tiled_prefill(&self, device: &Device) -> bool {
        !self.reference && self.flash_prefill && kernels::flash_enabled(device, self.head_dim)
    }
    /// Export the latest appended rows of a native attention ring in chronological
    /// order. The payload preserves the cache dtype and the already-applied RoPE.
    pub fn export_prefill_kv(
        &self,
        cache: &AttentionCache,
        position: usize,
    ) -> anyhow::Result<(Tensor<4>, Tensor<4>)> {
        anyhow::ensure!(
            !self.reference && cache.graph_position.is_none(),
            "expected an eager native KV cache"
        );
        let rows = cache
            .end
            .checked_sub(position)
            .filter(|&n| n > 0 && n <= cache.capacity)
            .ok_or_else(|| anyhow::anyhow!("tile lies outside the KV ring"))?;
        let begin = position % cache.capacity;
        let first = rows.min(cache.capacity - begin);
        let read = |t: &Tensor<4>| {
            let [b, h, _, d] = t.dims();
            let slice = |a, z| t.clone().slice([0..b, 0..h, a..z, 0..d]);
            let a = slice(begin, begin + first);
            if first == rows {
                a
            } else {
                Tensor::cat(vec![a, slice(0, rows - first)], 2)
            }
        };
        Ok((read(&cache.k), read(&cache.v)))
    }

    /// Append an owner's chronological, post-RoPE KV rows to a peer or decode
    /// cache. The caller orders deltas by layer and absolute token position.
    pub fn append_prefill_kv(
        &self,
        past: &mut Option<AttentionCache>,
        position: usize,
        k: Tensor<4>,
        v: Tensor<4>,
    ) -> anyhow::Result<()> {
        use burn::tensor::DType;
        let [batch, heads, rows, dim] = k.dims();
        let dtype = if self.kv_cache_f16 {
            DType::F16
        } else {
            DType::F32
        };
        anyhow::ensure!(
            !self.reference
                && batch > 0
                && rows > 0
                && heads == self.num_kv_heads
                && dim == self.head_dim
                && v.dims() == k.dims()
                && k.dtype() == dtype
                && v.dtype() == dtype
                && k.device() == v.device(),
            "incompatible owner KV tile"
        );
        anyhow::ensure!(
            past.as_ref().map_or(position == 0, |c| c.end == position
                && c.graph_position.is_none()
                && c.k.device() == k.device()
                && c.k.dims()[0] == batch
                && c.k.dtype() == dtype
                && c.k.dims()[1] == heads
                && c.k.dims()[3] == dim),
            "out-of-order or incompatible owner KV tile"
        );
        let end = position
            .checked_add(rows)
            .ok_or_else(|| anyhow::anyhow!("KV position overflow"))?;
        let start = past.as_ref().map_or(position, |c| c.start);
        let first_key = if self.window == 0 {
            start
        } else {
            start.max(position.saturating_sub(self.window - 1))
        };
        let capacity = (end - first_key)
            .checked_next_power_of_two()
            .ok_or_else(|| anyhow::anyhow!("KV capacity overflow"))?
            .max(256);
        let mut cache = past.take().unwrap_or_else(|| {
            AttentionCache::empty(
                batch,
                heads,
                dim,
                capacity,
                position,
                &k.device(),
                self.kv_cache_f16,
            )
        });
        if cache.capacity < capacity {
            (cache.k, cache.v) = kernels::cache_resize(cache.k, cache.v, capacity, position);
            cache.capacity = capacity;
        }
        let begin = position % cache.capacity;
        let first = rows.min(cache.capacity - begin);
        let write = |dst: Tensor<4>, t: Tensor<4>| {
            if first == rows {
                dst.slice_assign([0..batch, 0..heads, begin..begin + rows, 0..dim], t)
            } else {
                let a = t.clone().slice([0..batch, 0..heads, 0..first, 0..dim]);
                let b = t.slice([0..batch, 0..heads, first..rows, 0..dim]);
                dst.slice_assign([0..batch, 0..heads, begin..begin + first, 0..dim], a)
                    .slice_assign([0..batch, 0..heads, 0..rows - first, 0..dim], b)
            }
        };
        cache.k = write(cache.k, k);
        cache.v = write(cache.v, v);
        cache.end = end;
        cache.start = if self.window == 0 {
            start
        } else {
            start.max(end.saturating_sub(self.window))
        };
        cache.len = end - cache.start;
        cache.dispatch_generation = 0;
        *past = Some(cache);
        Ok(())
    }

    pub fn forward(&self, x: Tensor<3>, device: &Device) -> Tensor<3> {
        self.forward_cached(x, device, 0, &mut None)
    }
    pub fn forward_cached(
        &self,
        x: Tensor<3>,
        device: &Device,
        position: usize,
        past: &mut Option<AttentionCache>,
    ) -> Tensor<3> {
        self.forward_cached_with_rotary(x, device, position, past, &mut RotaryCache::default())
    }

    pub(crate) fn forward_cached_with_rotary(
        &self,
        x: Tensor<3>,
        device: &Device,
        position: usize,
        past: &mut Option<AttentionCache>,
        rotary: &mut RotaryCache,
    ) -> Tensor<3> {
        self.forward_cached_dispatch(x, device, position, past, rotary, None)
            .expect("local attention dispatch is infallible")
    }

    pub(crate) fn forward_cached_dispatch(
        &self,
        x: Tensor<3>,
        device: &Device,
        position: usize,
        past: &mut Option<AttentionCache>,
        rotary: &mut RotaryCache,
        remote: Option<
            &dyn Fn(
                Tensor<3>,
                Tensor<4>,
                Tensor<4>,
                usize,
                usize,
                usize,
                usize,
                u64,
                u64,
            ) -> anyhow::Result<Tensor<3>>,
        >,
    ) -> anyhow::Result<Tensor<3>> {
        anyhow::ensure!(
            remote.is_none()
                || (!self.reference && past.as_ref().is_none_or(|c| c.graph_position.is_none())),
            "remote attention requires native eager attention"
        );
        let [batch, rows, width] = x.dims();
        if self.prefill_tile_rows > 0 && rows > self.prefill_tile_rows && remote.is_none() {
            let mut next = past.clone();
            let mut parts = Vec::with_capacity(rows.div_ceil(self.prefill_tile_rows));
            for first in (0..rows).step_by(self.prefill_tile_rows) {
                let end = (first + self.prefill_tile_rows).min(rows);
                let input = x.clone().slice([0..batch, first..end, 0..width]);
                parts.push(self.forward_cached_dispatch(
                    input,
                    device,
                    position + first,
                    &mut next,
                    &mut RotaryCache::default(),
                    None,
                )?);
            }
            *past = next;
            return Ok(Tensor::cat(parts, 1));
        }
        if self.reference || x.is_autodiff() {
            return Ok(self.forward_cached_reference(x, device, position, past, rotary));
        }
        let [batch, seq, _] = x.dims();
        let residual = (self.q_lora.is_some() || self.v_lora.is_some()).then(|| x.clone());
        let [mut q, k, mut v] =
            PackedLinear::forward_shared([&self.q_proj, &self.k_proj, &self.v_proj], x);
        // Apply frozen deltas before RoPE and KV writes for both prefill and
        // all verifier rows. The reference path above handles training.
        if let Some(input) = residual {
            if let Some(adapter) = &self.q_lora {
                q = q + adapter.forward(input.clone());
            }
            if let Some(adapter) = &self.v_lora {
                v = v + adapter.forward(input);
            }
        }
        if let Some(cache) = past.as_mut() {
            if let Some(positions) = cache.graph_position.clone() {
                if cache.graph_prefill {
                    assert!(
                        position + seq <= cache.capacity
                            || (self.window > 0 && cache.capacity >= self.window + seq - 1)
                    );
                } else {
                    assert!(cache.capacity >= cache.graph_keys + seq - 1);
                }
                if self.use_rope {
                    (q, cache.k, cache.v) = kernels::graph_rotate_and_cache(
                        q,
                        k,
                        v,
                        cache.k.clone(),
                        cache.v.clone(),
                        positions.clone(),
                        self.rope_base,
                    );
                } else {
                    (cache.k, cache.v) = kernels::graph_cache_write(
                        k,
                        v,
                        cache.k.clone(),
                        cache.v.clone(),
                        positions.clone(),
                        0.0,
                    );
                }
                if cache.graph_prefill {
                    let start = if self.window == 0 {
                        0
                    } else {
                        position.saturating_sub(self.window - 1)
                    };
                    let ctx = kernels::attention_prefill(
                        q,
                        cache.k.clone(),
                        cache.v.clone(),
                        self.num_heads,
                        self.num_kv_heads,
                        self.head_dim,
                        position,
                        start,
                        self.window,
                        position + seq - start,
                        self.flash_prefill,
                    );
                    return Ok(self.o_proj.forward(ctx));
                }
                let ctx = kernels::graph_attention(
                    q,
                    cache.k.clone(),
                    cache.v.clone(),
                    positions,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    cache.graph_keys,
                    self.window,
                );
                return Ok(self.o_proj.forward(ctx));
            }
        }
        let factors = if self.use_rope {
            rotary.prefill_factors(device, seq, self.head_dim, position, self.rope_base)
        } else {
            None
        };
        let start = past.as_ref().map_or(position, |c| c.start);
        let key_start = if self.window == 0 {
            start
        } else {
            start.max(position.saturating_sub(self.window - 1))
        };
        let keys = position + seq - key_start;
        let mut cache = past.take().unwrap_or_else(|| {
            AttentionCache::empty(
                batch,
                self.num_kv_heads,
                self.head_dim,
                keys.next_power_of_two().max(256),
                position,
                device,
                self.kv_cache_f16,
            )
        });
        assert_eq!(
            cache.end, position,
            "append contiguous positions to an attention cache"
        );
        if keys > cache.capacity {
            let capacity = keys.next_power_of_two();
            (cache.k, cache.v) = kernels::cache_resize(cache.k, cache.v, capacity, position);
            cache.capacity = capacity;
        }
        if let Some(factors) = factors {
            (q, cache.k, cache.v) = factors.rotate_and_cache(q, k, v, cache.k, cache.v);
        } else {
            if self.use_rope {
                q = kernels::rope(q, self.num_heads, self.head_dim, position, self.rope_base);
            }
            (cache.k, cache.v) = kernels::cache_write(
                k,
                v,
                cache.k,
                cache.v,
                position,
                if self.use_rope { self.rope_base } else { 0.0 },
            );
        }
        let ctx = if let Some(remote) = remote {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            let generation = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let ctx = remote(
                q,
                cache.k.clone(),
                cache.v.clone(),
                position,
                key_start,
                keys,
                self.window,
                cache.dispatch_generation,
                generation,
            )?;
            cache.dispatch_generation = generation;
            ctx
        } else {
            kernels::attention_prefill(
                q,
                cache.k.clone(),
                cache.v.clone(),
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                position,
                key_start,
                self.window,
                keys,
                self.flash_prefill,
            )
        };
        cache.end = position + seq;
        cache.start = if self.window == 0 {
            start
        } else {
            start.max(cache.end.saturating_sub(self.window))
        };
        cache.len = cache.end - cache.start;
        *past = Some(cache);
        Ok(self.o_proj.forward(ctx))
    }
    #[cfg(all(feature = "north-facet", feature = "cuda"))]
    pub(super) fn empty_graph_cache(
        &self,
        bound: usize,
        chunk: usize,
        device: &Device,
    ) -> AttentionCache {
        let capacity = if self.window == 0 {
            bound
        } else {
            // Preserve earlier keys while a whole chunk writes across wrap.
            bound.min(self.window.saturating_add(chunk - 1))
        };
        AttentionCache::empty(
            1,
            self.num_kv_heads,
            self.head_dim,
            capacity,
            0,
            device,
            self.kv_cache_f16,
        )
    }

    pub(crate) fn prepare_graph_cache(
        &self,
        cache: &mut Option<AttentionCache>,
        positions: Tensor<1, Int>,
        position: usize,
        bound: usize,
        detach: bool,
    ) {
        let cache = cache.as_mut().expect("prefill before graph decode");
        let keys = if self.window == 0 {
            bound
        } else {
            bound.min(self.window)
        };
        if detach || cache.capacity < keys {
            // Detach snapshots before entering the session's private mutation path.
            let capacity = cache.capacity.max(keys.next_power_of_two());
            (cache.k, cache.v) =
                kernels::cache_resize(cache.k.clone(), cache.v.clone(), capacity, position);
            cache.capacity = capacity;
        }
        cache.graph_keys = keys;
        cache.graph_position = Some(positions);
    }

    fn forward_cached_reference(
        &self,
        x: Tensor<3>,
        device: &Device,
        position: usize,
        past: &mut Option<AttentionCache>,
        rotary: &mut RotaryCache,
    ) -> Tensor<3> {
        let [batch, seq, _] = x.dims();
        let q = self.q_proj.forward(x.clone());
        let q = if let Some(lora) = &self.q_lora {
            q + lora.forward(x.clone())
        } else {
            q
        };
        let mut q = q
            .reshape([batch, seq, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let mut k = self
            .k_proj
            .forward(x.clone())
            .reshape([batch, seq, self.num_kv_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = self.v_proj.forward(x.clone());
        let v = if let Some(lora) = &self.v_lora {
            v + lora.forward(x)
        } else {
            v
        };
        let mut v = v
            .reshape([batch, seq, self.num_kv_heads, self.head_dim])
            .swap_dims(1, 2);
        if self.use_rope {
            let table = rotary.reference.get_or_insert_with(|| {
                RotaryTable::new(position, seq, self.head_dim, self.rope_base, device)
            });
            q = table.apply(q);
            k = table.apply(k);
        }
        if self.kv_cache_f16 {
            k = k.cast(FloatDType::F16);
            v = v.cast(FloatDType::F16);
        }
        let past_len = past.as_ref().map_or(0, |cache| cache.len);
        assert!(position >= past_len);
        if let Some(cache) = past.take() {
            k = Tensor::cat(vec![AttentionCache::prefix(cache.k, past_len), k], 2);
            v = Tensor::cat(vec![AttentionCache::prefix(cache.v, past_len), v], 2);
        }
        let keys = k.dims()[2];
        let keep = if self.window == 0 {
            keys
        } else {
            keys.min(self.window)
        };
        *past = Some(AttentionCache {
            k: k.clone().slice([
                0..batch,
                0..self.num_kv_heads,
                keys - keep..keys,
                0..self.head_dim,
            ]),
            v: v.clone().slice([
                0..batch,
                0..self.num_kv_heads,
                keys - keep..keys,
                0..self.head_dim,
            ]),
            capacity: keep,
            start: position + seq - keep,
            end: position + seq,
            len: keep,
            dispatch_generation: 0,
            graph_position: None,
            graph_keys: 0,
            graph_prefill: false,
        });
        let groups = self.num_heads / self.num_kv_heads;
        // Represent the query heads sharing one KV head as extra query rows.
        let q = q.reshape([batch, self.num_kv_heads, groups * seq, self.head_dim]);
        let k = k.cast(FloatDType::F32);
        let v = v.cast(FloatDType::F32);
        let scores = (q.matmul(k.swap_dims(2, 3)) * (1.0 / (self.head_dim as f64).sqrt()))
            .reshape([batch, self.num_heads, seq, keys]);
        let scores = if seq == 1 && (self.window == 0 || keys <= self.window) {
            scores
        } else {
            scores
                + attention_mask(
                    seq,
                    keys,
                    position,
                    position - past_len,
                    self.window,
                    device,
                )
        };
        let ctx = activation::softmax(scores, 3)
            .reshape([batch, self.num_kv_heads, groups * seq, keys])
            .matmul(v)
            .reshape([batch, self.num_heads, seq, self.head_dim])
            .swap_dims(1, 2)
            .reshape([batch, seq, self.num_heads * self.head_dim]);
        self.o_proj.forward(ctx)
    }
}

#[cfg(all(
    test,
    any(feature = "cuda", all(feature = "metal", target_os = "macos"))
))]
mod tests {
    use super::*;
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn incremental_cache_matches_prefill_across_window_boundary_cuda() {
        check_incremental_cache(Device::cuda(0));
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal"]
    fn incremental_cache_matches_prefill_across_window_boundary_metal() {
        check_incremental_cache(Device::metal());
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires Metal via WGPU"]
    fn incremental_cache_matches_prefill_across_window_boundary_wgpu_metal() {
        check_incremental_cache(Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice));
    }

    fn check_incremental_cache(device: Device) {
        use crate::loader::tests::f32_bytes;
        use crate::packed::PackedWeight;
        use burn::tensor::{Shape, TensorData};
        let cfg = NorthConfig {
            hidden_size: 4,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 2,
            sliding_window: 2,
            kv_cache_f16: false,
            sliding_pattern: vec![true],
            ..NorthConfig::default()
        };
        let mut attn = NorthAttention::new(&cfg, 0, &device);
        assert!(!attn.reference);
        let identity: Vec<f32> = (0..16)
            .map(|i| if i / 4 == i % 4 { 1.0 } else { 0.0 })
            .collect();
        let kv = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let pack =
            |v: &[f32], shape| PackedWeight::from_gguf(&f32_bytes(v), shape, 0, &device).unwrap();
        attn.q_proj.load(pack(&identity, Shape::new([4, 4])));
        attn.k_proj.load(pack(&kv, Shape::new([2, 4])));
        attn.v_proj.load(pack(&kv, Shape::new([2, 4])));
        attn.o_proj.load(pack(&identity, Shape::new([4, 4])));
        let input: Vec<f32> = (0..16).map(|i| (i as f32 - 7.0) * 0.125).collect();
        let input = Tensor::<3>::from_data(TensorData::new(input, [1, 4, 4]), &device);
        let full = attn
            .forward(input.clone(), &device)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let mut past = Some(AttentionCache::empty(1, 1, 2, 2, 0, &device, false));
        let mut pieces = Vec::new();
        for i in 0..4 {
            pieces.push(attn.forward_cached(
                input.clone().slice([0..1, i..i + 1, 0..4]),
                &device,
                i,
                &mut past,
            ));
        }
        assert_eq!(past.as_ref().unwrap().len, 2);
        let cached = Tensor::cat(pieces, 1)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (a, b) in full.iter().zip(cached) {
            assert!((a - b).abs() < 1e-4, "prefill {a} != cached {b}");
        }
        #[cfg(all(feature = "north-facet", feature = "cuda"))]
        if crate::target::Target::of(&device) == crate::target::Target::Cuda {
            // Window two, chunks of two: the fourth write wraps to slot zero.
            // Read the final token via a separate view of the original buffers.
            let mut bound = Some(attn.empty_graph_cache(4, 2, &device));
            assert_eq!(bound.as_ref().unwrap().capacity, 3);
            let mut pieces = Vec::new();
            for start in [0, 2] {
                let pos = Tensor::<1, Int>::from_data([start as i32], &device);
                attn.prepare_graph_cache(&mut bound, pos, start, 4, false);
                let mut batch = bound.clone();
                batch.as_mut().unwrap().graph_prefill = true;
                pieces.push(attn.forward_cached(
                    input.clone().slice([0..1, start..start + 2, 0..4]),
                    &device,
                    start,
                    &mut batch,
                ));
            }
            let result = Tensor::cat(pieces, 1)
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
            for (a, b) in full.iter().zip(result) {
                assert!((a - b).abs() < 1e-4);
            }
            let pos = Tensor::<1, Int>::from_data([3i32], &device);
            attn.prepare_graph_cache(&mut bound, pos, 3, 4, false);
            let last = attn.forward_cached(
                input.clone().slice([0..1, 3..4, 0..4]),
                &device,
                3,
                &mut bound,
            );
            for (a, b) in full[12..]
                .iter()
                .zip(last.to_data().try_to_vec::<f32>().unwrap())
            {
                assert!((a - b).abs() < 1e-4);
            }
        }
        let mut half_attn = attn.clone();
        half_attn.kv_cache_f16 = true;
        let expected_half = half_attn
            .forward(input.clone(), &device)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let mut half_cache = Some(AttentionCache::empty(1, 1, 2, 2, 0, &device, true));
        let mut outputs = Vec::new();
        outputs.push(half_attn.forward_cached(
            input.clone().slice([0..1, 0..1, 0..4]),
            &device,
            0,
            &mut half_cache,
        ));
        outputs.push(half_attn.forward_cached(
            input.clone().slice([0..1, 1..4, 0..4]),
            &device,
            1,
            &mut half_cache,
        ));
        let cached_half = Tensor::cat(outputs, 1)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(
            half_cache.as_ref().unwrap().k.dtype(),
            burn::tensor::DType::F16
        );
        for (a, b) in expected_half.iter().zip(cached_half) {
            assert!((a - b).abs() < 1e-4, "half cache chunk {a} != {b}");
        }
        // A multi-token append must retain the past needed by its earliest
        // query, even when it grows the ring beyond the sliding-window size.
        let mut chunks = Some(AttentionCache::empty(1, 1, 2, 2, 0, &device, false));
        let a = attn.forward_cached(
            input.clone().slice([0..1, 0..1, 0..4]),
            &device,
            0,
            &mut chunks,
        );
        let b = attn.forward_cached(
            input.clone().slice([0..1, 1..4, 0..4]),
            &device,
            1,
            &mut chunks,
        );
        let chunked = Tensor::cat(vec![a, b], 1)
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(chunks.as_ref().unwrap().capacity >= 4);
        for (a, b) in full.iter().zip(chunked) {
            assert!((a - b).abs() < 1e-4, "chunked ring {b} != {a}");
        }

        // Forking a cache must preserve value semantics when one branch wraps
        // and overwrites slots still needed by the other branch.
        let mut original = Some(AttentionCache::empty(1, 1, 2, 2, 0, &device, false));
        attn.forward_cached(
            input.clone().slice([0..1, 0..2, 0..4]),
            &device,
            0,
            &mut original,
        )
        .to_data();
        let mut snapshot = original.clone();
        for i in 2..4 {
            attn.forward_cached(
                input.clone().slice([0..1, i..i + 1, 0..4]),
                &device,
                i,
                &mut original,
            )
            .to_data();
        }
        let branch = attn
            .forward_cached(
                input.clone().slice([0..1, 0..1, 0..4]),
                &device,
                2,
                &mut snapshot,
            )
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let branch_input = Tensor::cat(
            vec![
                input.clone().slice([0..1, 0..2, 0..4]),
                input.slice([0..1, 0..1, 0..4]),
            ],
            1,
        );
        let expected = attn
            .forward(branch_input, &device)
            .slice([0..1, 2..3, 0..4])
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (a, b) in branch.iter().zip(expected) {
            assert!((a - b).abs() < 1e-4, "cache snapshot {a} != {b}");
        }
    }
    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires Metal"]
    fn north_reference_cache_crosses_sliding_window_native_metal() {
        north_reference_cache_crosses_sliding_window(Device::metal());
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires Metal"]
    fn north_reference_cache_crosses_sliding_window_metal() {
        north_reference_cache_crosses_sliding_window(Device::wgpu_msl(
            burn::tensor::DeviceKind::DefaultDevice,
        ));
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn north_reference_cache_crosses_sliding_window_cuda() {
        north_reference_cache_crosses_sliding_window(Device::cuda(0));
    }

    fn north_reference_cache_crosses_sliding_window(dev: Device) {
        use crate::loader::tests::f32_bytes;
        use crate::packed::PackedWeight;
        use burn::tensor::{DType, Shape, TensorData};
        for (width, f16) in [(2, false), (2, true), (128, true)] {
            let cfg = NorthConfig {
                hidden_size: 2 * width,
                num_heads: 2,
                num_kv_heads: 1,
                head_dim: width,
                sliding_window: 3,
                kv_cache_f16: f16,
                sliding_pattern: vec![true],
                ..NorthConfig::default()
            };
            let mut attn = NorthAttention::new(&cfg, 0, &dev);
            attn.reference = true;
            let hidden = 2 * width;
            let ident: Vec<f32> = (0..hidden * hidden)
                .map(|i| if i / hidden == i % hidden { 1.0 } else { 0.0 })
                .collect();
            let kv = &ident[..width * hidden];
            let pack = |values: &[f32], shape| {
                PackedWeight::from_gguf(&f32_bytes(values), shape, 0, &dev).unwrap()
            };
            attn.q_proj.load(pack(&ident, Shape::new([hidden, hidden])));
            attn.k_proj.load(pack(kv, Shape::new([width, hidden])));
            attn.v_proj.load(pack(kv, Shape::new([width, hidden])));
            attn.o_proj.load(pack(&ident, Shape::new([hidden, hidden])));
            let x: Vec<f32> = (0..6 * hidden)
                .map(|i| (i as f32 % 23.0 - 11.0) / 17.0)
                .collect();
            let x = Tensor::<3>::from_data(TensorData::new(x, [1, 6, hidden]), &dev);
            let full = attn
                .forward(x.clone(), &dev)
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
            // Single-token decode and a multi-token append both cross the window.
            let mut cache = None;
            let mut parts = Vec::new();
            for (start, end) in [(0, 1), (1, 2), (2, 5), (5, 6)] {
                parts.push(attn.forward_cached(
                    x.clone().slice([0..1, start..end, 0..hidden]),
                    &dev,
                    start,
                    &mut cache,
                ));
            }
            let cache = cache.unwrap();
            assert_eq!((cache.start, cache.end, cache.len), (3, 6, 3));
            assert_eq!(cache.k.dtype(), if f16 { DType::F16 } else { DType::F32 });
            use crate::model::cohere::NorthCache;
            let mut evicted = NorthCache {
                layers: vec![Some(cache)],
                position: 6,
            };
            assert!(!evicted.rewind(5));
            assert_eq!(evicted.position, 6);
            let mut untrimmed = None;
            let _ = attn.forward_cached(
                x.clone().slice([0..1, 0..2, 0..hidden]),
                &dev,
                0,
                &mut untrimmed,
            );
            let _ = attn.forward_cached(
                x.clone().slice([0..1, 2..3, 0..hidden]),
                &dev,
                2,
                &mut untrimmed,
            );
            let mut branch = NorthCache {
                layers: vec![untrimmed],
                position: 3,
            };
            assert!(branch.rewind(1));
            let branch_output = attn
                .forward_cached(
                    x.clone().slice([0..1, 1..3, 0..hidden]),
                    &dev,
                    branch.position,
                    &mut branch.layers[0],
                )
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
            for (got, want) in branch_output.iter().zip(&full[hidden..3 * hidden]) {
                assert!(
                    (got - want).abs() < 1e-4,
                    "rewind {got} != {want} (F16={f16})"
                );
            }
            let chunked = Tensor::cat(parts, 1).to_data().try_to_vec::<f32>().unwrap();
            for (&a, &b) in full.iter().zip(&chunked) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "prefill {a} != cached {b} (F16={f16})"
                );
            }
        }
    }
}
