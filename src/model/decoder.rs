//! Architecture-level inference, independent of tokenizers and chat templates.

use super::Model;
use crate::GgufLoader;
use burn::tensor::{Device, Int, Tensor, TensorData};

/// Plan and record one shape-stable step. The caller must retain its inputs
/// and output for as long as it replays the graph.
pub(super) fn capture_step<T>(
    device: &Device,
    step: impl Fn() -> T,
) -> anyhow::Result<(burn::backend::BackendGraph<burn::backend::Dispatch>, T)> {
    use burn::backend::{Backend, Dispatch};
    let dispatch = device.as_dispatch();
    Dispatch::graph_prepare(dispatch)?;
    let capture = (|| {
        // Match Burn's planning protocol. Hold each run's result until
        // end_run accounts for its allocations, then drop it.
        for run in 0..4 {
            if run != 0 {
                Dispatch::graph_start_run(dispatch)?;
            }
            let output = step();
            let settled = Dispatch::graph_end_run(dispatch)?;
            drop(output);
            if settled {
                break;
            }
        }
        Dispatch::graph_start_capture(dispatch)?;
        let output = step();
        Ok((Dispatch::graph_stop_capture(dispatch)?, output))
    })();
    if capture.is_err() {
        let _ = Dispatch::graph_stop_capture(dispatch);
    }
    capture
}

#[derive(Clone, Copy, Debug)]
pub struct LoadOptions {
    pub q8_activations: bool,
    pub kv_f16: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            q8_activations: false,
            kv_f16: true,
        }
    }
}

/// A causal decoder with independent cache state and last-token logits.
///
/// Use a typed cache to feed tensor inputs directly, or start a token-ID session
/// for an architecture-independent generation loop. The model owns weights;
/// the cache or session belongs to a single sequence and must not be shared.
pub trait DecoderModel: Model {
    const ARCHITECTURE: &'static str;
    type Cache;

    fn load_decoder(
        loader: &GgufLoader,
        options: LoadOptions,
        device: &Device,
    ) -> anyhow::Result<Self>
    where
        Self: Sized;

    fn new_cache(&self) -> Self::Cache;
    fn cache_position(cache: &Self::Cache) -> usize;

    /// Append token IDs of shape `[1, chunk_len]` on the model's device.
    /// Returns logits of shape `[1, 1, vocab]`.
    fn append(&self, ids: Tensor<2, Int>, cache: &mut Self::Cache) -> anyhow::Result<Tensor<3>>;

    /// Append a prompt chunk that does not need logits. Implementations may skip
    /// the language-model head.
    fn append_without_logits(
        &self,
        ids: Tensor<2, Int>,
        cache: &mut Self::Cache,
    ) -> anyhow::Result<()> {
        self.append(ids, cache).map(drop)
    }

    fn prefill_chunk_size(&self, _prompt_tokens: usize) -> usize {
        32
    }

    fn supports_continuation(&self, _device: &Device) -> bool {
        false
    }

    /// Rewind a continuation-capable cache. On false, leave it intact.
    fn rewind_cache(&self, _cache: &mut Self::Cache, _position: usize) -> bool {
        false
    }

    /// The device must match the loaded weights. The end-position hint is used
    /// by backends that reserve decode state in advance.
    fn decoder_session(&self, device: Device, _end_position: usize) -> Box<dyn TextSession + '_>
    where
        Self: Sized,
    {
        cached_session(self, device)
    }
}

pub trait TextSession {
    /// Append a prompt chunk, returning last-token logits on the device.
    /// After decode, only sessions supporting continuation can prefill again.
    fn prefill(&mut self, ids: &[u32]) -> anyhow::Result<Tensor<3>>;

    /// Append a prompt chunk whose logits won't be read by the caller.
    fn prefill_without_logits(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        self.prefill(ids).map(drop)
    }

    /// Whether new prompt tokens can be appended after generation.
    fn supports_continuation(&self) -> bool {
        false
    }

    /// Discard tokens after an exact shared prefix. On false, leave state intact.
    fn rewind(&mut self, _position: usize) -> bool {
        false
    }

    /// Append one generated token and read back next-token logits.
    fn decode(&mut self, token: u32) -> anyhow::Result<Vec<f32>>;

    /// Consume last-token logits before another step can reuse graph storage.
    fn decode_with(
        &mut self,
        token: u32,
        consume: &mut dyn FnMut(Tensor<3>) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        consume(self.prefill(&[token])?)
    }

    /// Average steady decode throughput for this session, in tokens per second.
    /// Returns `None` until there is a measurement that excludes backend setup.
    fn steady_decode_rate(&self) -> Option<f64> {
        None
    }
}

pub(super) fn validate_chunk(
    ids: &Tensor<2, Int>,
    position: usize,
    context: usize,
) -> anyhow::Result<()> {
    let [batch, len] = ids.dims();
    anyhow::ensure!(
        batch == 1 && len != 0 && len <= context.saturating_sub(position),
        "context exceeded or invalid token chunk"
    );
    Ok(())
}

pub(super) fn tokens(ids: &[u32], device: &Device) -> anyhow::Result<Tensor<2, Int>> {
    anyhow::ensure!(!ids.is_empty(), "prefill requires at least one token");
    let values = ids
        .iter()
        .map(|&id| i32::try_from(id))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Tensor::from_data(
        TensorData::new(values, [1, ids.len()]),
        device,
    ))
}

pub(super) fn cached_session<M: DecoderModel>(
    model: &M,
    device: Device,
) -> Box<dyn TextSession + '_> {
    Box::new(CachedSession {
        model,
        cache: model.new_cache(),
        device,
        decoding: false,
    })
}

struct CachedSession<'a, M: DecoderModel> {
    model: &'a M,
    cache: M::Cache,
    device: Device,
    decoding: bool,
}

impl<M: DecoderModel> CachedSession<'_, M> {
    fn check_prefill(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.decoding || self.supports_continuation(),
            "cannot prefill after decoding starts"
        );
        Ok(())
    }
}

impl<M: DecoderModel> TextSession for CachedSession<'_, M> {
    fn prefill(&mut self, ids: &[u32]) -> anyhow::Result<Tensor<3>> {
        self.check_prefill()?;
        self.model
            .append(tokens(ids, &self.device)?, &mut self.cache)
    }

    fn prefill_without_logits(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        self.check_prefill()?;
        self.model
            .append_without_logits(tokens(ids, &self.device)?, &mut self.cache)
    }

    fn supports_continuation(&self) -> bool {
        self.model.supports_continuation(&self.device)
    }

    fn rewind(&mut self, position: usize) -> bool {
        self.supports_continuation() && self.model.rewind_cache(&mut self.cache, position)
    }

    fn decode(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(
            M::cache_position(&self.cache) > 0,
            "prefill before decoding"
        );
        let output = self
            .model
            .append(tokens(&[token], &self.device)?, &mut self.cache)?;
        self.decoding = true;
        Ok(output.try_to_data()?.try_to_vec::<f32>()?)
    }
}
