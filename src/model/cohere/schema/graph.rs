//! CUDA replay with a shared transformer and exact-width projection graphs.
use super::*;
use crate::{
    kernel::attention::refresh_inputs,
    model::{cohere::NorthCache, decoder::capture_step},
    target::Target,
};
use burn::{
    backend::{Backend, BackendGraph, Dispatch},
    tensor::IntDType,
};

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
pub struct NorthSchemaSession<'a> {
    // Release readers before their input buffers.
    heads: HashMap<usize, Replay>,
    transformer: Replay,
    token: Tensor<2, Int>,
    position: Tensor<1, Int>,
    _cache: NorthCache,
    model: &'a NorthMiniCode,
    schema: &'a NorthSchema,
    capacity: usize,
    #[cfg(test)]
    pub(super) dense: bool,
}

impl<'a> NorthSchemaSession<'a> {
    pub fn new(model: &'a NorthMiniCode, schema: &'a NorthSchema, capacity: usize) -> Result<Self> {
        model.validate_schema(schema)?;
        let device = &schema.device;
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
        let mut cache = model.new_cache();
        for (layer, slot) in model.layers.iter().zip(&mut cache.layers) {
            *slot = Some(layer.attn.empty_graph_cache(capacity, device));
        }
        model.prepare_graph_cache(&mut cache, position.clone(), capacity, false);
        device.sync()?;
        let transformer = Replay::capture(device, || {
            let x = model.prefill_hidden(token.clone(), device, &mut cache.clone());
            let h = x.dims()[2];
            prefill::input_norm(x, &model.final_norm).reshape([1, h])
        })?;
        Ok(Self {
            heads: HashMap::new(),
            transformer,
            token,
            position,
            _cache: cache,
            model,
            schema,
            capacity,
            #[cfg(test)]
            dense: false,
        })
    }

    /// Number of distinct branching states visited and captured so far.
    pub fn captured_heads(&self) -> usize {
        self.heads.len()
    }

    /// Prompt and forced tokens replay only the transformer. A branching state
    /// replays its own head and reads back just the scores for its token IDs.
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
                for &id in pending {
                    (self.token, self.position) =
                        refresh_inputs(self.token.clone(), self.position.clone(), id, cursor);
                    // Safety: all graph inputs, KV and the hidden output remain
                    // live in this session. Writes and consumers are ordered on
                    // the same stream. No replay buffer escapes to the caller.
                    unsafe {
                        Dispatch::graph_replay(device.as_dispatch(), &self.transformer.graph)?;
                    }
                    cursor += 1;
                }
                let projection = match self.heads.entry(index) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let run = || {
                            let x = self.transformer.output.clone();
                            #[cfg(test)]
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

impl Drop for NorthSchemaSession<'_> {
    fn drop(&mut self) {
        let _ = self.schema.device.sync();
    }
}
