//! CUDA replay with a shared transformer and exact-width projection graphs.
use super::*;
use crate::{
    kernel::attention::refresh_inputs,
    model::{
        cohere::{NorthCache, NorthTensorCores},
        decoder::capture_step,
    },
    target::Target,
};
use burn::{
    backend::{Backend, BackendGraph, Dispatch},
    tensor::IntDType,
};

impl NorthMiniCode {
    /// Eager prompt work only. Captured decode and verification must keep
    /// their graph boundaries and shared position buffer intact.
    pub(in crate::model::cohere) fn prefill_graph_chunk(
        &self,
        ids: &[u32],
        device: &Device,
        cache: &mut NorthCache,
        taps: &[usize],
    ) -> Result<Vec<Tensor<3>>> {
        let offset =
            Tensor::<1, Int>::from_data([cache.position as i32], device).cast(IntDType::I32);
        for layer in cache.layers.iter_mut().flatten() {
            layer.graph_prefill = true;
            layer.graph_position = Some(offset.clone());
        }
        let mut outputs = Vec::with_capacity(taps.len());
        self.try_prefill_with_taps(tokens(ids, device)?, device, cache, |index, x| {
            if taps.contains(&index) {
                outputs.push(x.clone());
            }
            // Bound Burn Fusion plan matching to one transformer layer.
            // Submit queued kernels without waiting for GPU completion.
            device.flush()
        })?;
        Ok(outputs)
    }
}

struct Replay {
    graph: BackendGraph<Dispatch>,
    output: Tensor<2>,
}

impl Replay {
    fn capture(device: &Device, run: impl Fn() -> Tensor<2>) -> Result<Self> {
        // Resolve kernel compilation and tuning outside capture.
        for _ in 0..2 {
            let _ = run().try_to_data()?.try_to_vec::<f32>()?;
        }
        let (graph, output) = capture_step(device, run)?;
        Ok(Self { graph, output })
    }
}

/// Reuse across independent prompts on one CUDA device. Capacity includes
/// the prompt and reply. Each call starts at position zero and overwrites
/// the private KV cache before attending to it.
pub struct NorthSchemaSession<'a, S = NorthSchema> {
    // Release readers before their input buffers.
    heads: HashMap<usize, Replay>,
    transformer: Replay,
    token: Tensor<2, Int>,
    position: Tensor<1, Int>,
    cache: NorthCache,
    prefill_chunk: usize,
    model: &'a NorthMiniCode,
    schema: &'a S,
    device: Device,
    capacity: usize,
    pub(super) dense: bool,
}

impl<'a> NorthSchemaSession<'a> {
    pub fn new(model: &'a NorthMiniCode, schema: &'a NorthSchema, capacity: usize) -> Result<Self> {
        model.validate_schema(schema)?;
        Self::init(model, schema, &schema.device, capacity)
    }
}

impl<'a, S> NorthSchemaSession<'a, S> {
    fn init(
        model: &'a NorthMiniCode,
        schema: &'a S,
        device: &Device,
        capacity: usize,
    ) -> Result<Self> {
        Self::init_width(model, schema, device, capacity, 1)
    }

    fn init_width(
        model: &'a NorthMiniCode,
        schema: &'a S,
        device: &Device,
        capacity: usize,
        width: usize,
    ) -> Result<Self> {
        ensure!(
            Target::of(device) == Target::Cuda && model.uses_graphs(device),
            "North CUDA graph replay unavailable"
        );
        ensure!(
            (2..=model.context.min(i32::MAX as usize)).contains(&capacity),
            "invalid graph capacity"
        );
        ensure!(
            model.lm_head.weight.is_some() && !model.layers.is_empty(),
            "expected loaded North model"
        );
        let token = Tensor::<2, Int>::from_data([[0i32]], device).cast(IntDType::I32);
        let position = Tensor::<1, Int>::from_data([0i32], device).cast(IntDType::I32);
        let prefill_chunk = model.prefill_chunk_size(capacity).min(capacity);
        let mut cache = model.new_cache();
        for (layer, slot) in model.layers.iter().zip(&mut cache.layers) {
            *slot = Some(
                layer
                    .attn
                    // Speculative rows can be rejected after writing KV. Keep
                    // them outside the live window until a prefix commits.
                    .empty_graph_cache(capacity + width - 1, prefill_chunk.max(width), device),
            );
        }
        model.prepare_graph_cache(&mut cache, position.clone(), capacity, false);
        device.sync()?;
        let transformer = Replay::capture(device, || {
            let x = model.prefill_hidden(token.clone(), device, &mut cache.clone());
            let h = x.dims()[2];
            prefill::input_norm(x, &model.final_norm).reshape([1, h])
        })?;
        // The graph has captured the decode path. Subsequent eager calls
        // reuse these same allocations with batched attention and routing.
        for layer in cache.layers.iter_mut().flatten() {
            layer.graph_prefill = true;
        }
        Ok(Self {
            heads: HashMap::new(),
            transformer,
            token,
            position,
            cache,
            // Scalar packed prefill can cost more than single-token replay.
            // Preserve replay unless the caller configured tensor cores or
            // explicitly asks for batched prefill via with_prefill_chunk.
            prefill_chunk: if model.execution.tensor_cores == NorthTensorCores::Off {
                1
            } else {
                prefill_chunk
            },
            model,
            schema,
            device: device.clone(),
            capacity,
            dense: false,
        })
    }

    /// Score the full vocabulary for comparison with indexed projection.
    pub fn with_dense_projection(mut self, enabled: bool) -> Self {
        self.dense = enabled;
        self
    }
    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }
    /// Run a prompt-only pass, for measuring prefill independently.
    pub fn prefill_only(&mut self, prompt: &[u32], chunk: usize) -> Result<()> {
        ensure!(
            !prompt.is_empty()
                && prompt.len() < self.capacity
                && prompt.iter().all(|&id| (id as usize) < self.model.vocab)
                && (1..=self.prefill_chunk).contains(&chunk),
            "invalid prefill"
        );
        let saved = self.prefill_chunk;
        self.prefill_chunk = chunk;
        let result = self.advance(prompt, prompt.len(), &mut 0);
        self.prefill_chunk = saved;
        result
    }
    /// Number of distinct branching states visited and captured so far.
    pub fn captured_heads(&self) -> usize {
        self.heads.len()
    }

    /// Limit prompt chunks without resizing the captured cache. One selects
    /// pure token replay. Larger values are capped by the model workspace.
    pub fn with_prefill_chunk(mut self, chunk: usize) -> Self {
        let limit = self
            .model
            .prefill_chunk_size(self.capacity)
            .min(self.capacity);
        self.prefill_chunk = chunk.clamp(1, limit);
        self
    }

    fn prefill_at(&mut self, ids: &[u32], cursor: &mut usize) -> Result<()> {
        let device = &self.device;
        self.cache.position = *cursor;
        for chunk in ids.chunks(self.prefill_chunk) {
            self.model
                .prefill_graph_chunk(chunk, device, &mut self.cache, &[])?;
            *cursor += chunk.len();
        }

        Ok(())
    }

    fn advance(&mut self, pending: &[u32], prompt_len: usize, cursor: &mut usize) -> Result<()> {
        // Defer prefill until the first choice, after prompt validation.
        // Leave the last token to populate the captured hidden output.
        let mut replay = pending;
        if *cursor == 0 && prompt_len > 2 && self.prefill_chunk > 1 {
            let prefix = prompt_len - 1;
            self.prefill_at(&pending[..prefix], cursor)?;
            replay = &pending[prefix..];
        }
        for &id in replay {
            (self.token, self.position) =
                refresh_inputs(self.token.clone(), self.position.clone(), id, *cursor);
            // Safety: all graph inputs, KV and the hidden output remain
            // live in this session. Writes and consumers are ordered on
            // the same stream. No replay buffer escapes to the caller.
            unsafe {
                Dispatch::graph_replay(self.device.as_dispatch(), &self.transformer.graph)?;
            }
            *cursor += 1;
        }
        Ok(())
    }
}

impl NorthSchemaSession<'_> {
    /// Prefill the prompt prefix in batches, then replay the final prompt
    /// token and subsequent decode steps. Forced tokens skip projection.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        sampler: &mut Sampler,
        rng: &mut impl rand::Rng,
        limit: usize,
    ) -> Result<Vec<u32>> {
        let device = &self.schema.device;
        let mut cursor = 0;
        let head = self.model.lm_head.weight.as_ref().unwrap();
        self.schema.generate(
            prompt,
            self.capacity,
            self.model.vocab,
            sampler,
            rng,
            limit,
            |pending, index, rows| {
                self.advance(pending, prompt.len(), &mut cursor)?;
                let projection = match self.heads.entry(index) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let run = || {
                            let x = self.transformer.output.clone();
                            if self.dense {
                                return head.matmul(x, 0).select(1, rows.clone().flatten(0, 1))
                                    * self.model.logit_scale;
                            }
                            head.vocabulary_rows(x, rows.clone()) * self.model.logit_scale
                        };
                        e.insert(Replay::capture(device, run)?)
                    }
                };
                // Safety: schema owns immutable row IDs, the transformer output
                // has a stable address, and readback completes before reuse.
                unsafe {
                    Dispatch::graph_replay(device.as_dispatch(), &projection.graph)?;
                }
                Ok(projection
                    .output
                    .clone()
                    .try_to_data()?
                    .try_to_vec::<f32>()?)
            },
        )
    }
}

impl<S> Drop for NorthSchemaSession<'_, S> {
    fn drop(&mut self) {
        let _ = self.device.sync();
    }
}

mod constraint;
mod dag;
pub use dag::{DagSession, SyntaxDag};
