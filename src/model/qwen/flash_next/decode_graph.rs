use super::{Attention, Block, FlashNext, FlashNextCache, State, read_route_host, routes};
use anyhow::{Context, Result, ensure};
use burn::{
    backend::{Dispatch, DispatchDevice, backend_extension, tensor::FloatTensor},
    tensor::{Device, Graph, Tensor as BurnTensor, TensorData, capture},
};
use burn_cubecl::{CubeBackend, CubeDevice, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::prelude::*;
use cubecl_environment::stream::StreamId;
use std::sync::{Arc, mpsc};

type LocalWork<'a> = Option<&'a mut dyn FnMut() -> Result<()>>;
type ExpertSum<'a> = &'a mut dyn FnMut(
    usize,
    TensorData,
    &[Vec<(usize, f32)>],
    LocalWork<'_>,
) -> Result<BurnTensor<2>>;

/// Owns recurrent layer graphs and their mutable device buffers for a
/// single frontend stream. Prefill uses the existing batched path.
pub struct RoutedDecode<'model> {
    model: &'model FlashNext,
    direct: bool,
    overlap_shared: bool,
    defer_graph_shared: bool,
    overlap_snapshots: bool,
    ngrams: Option<mpsc::SyncSender<NgramJob>>,
    layers: Vec<LayerExecution<'model>>,
    shared_graphs: Option<Vec<SharedExecution<'model>>>,
    capture_budget: CaptureBudget,
}

enum LayerExecution<'model> {
    Eager,
    Capture,
    Graph(Box<LayerGraph<'model>>),
}

struct NgramJob {
    history: [u32; 2],
    valid: usize,
    token: u32,
    done: mpsc::SyncSender<Result<Vec<u8>>>,
}

fn ngram_worker(model: &FlashNext) -> mpsc::SyncSender<NgramJob> {
    let (send, jobs) = mpsc::sync_channel::<NgramJob>(1);
    let ngrams = Arc::clone(&model.ple.ngrams);
    let weights = model.weights.clone();
    std::thread::spawn(move || {
        while let Ok(job) = jobs.recv() {
            let rows = ngrams.rows(&weights, &job.history[..job.valid], &[job.token]);
            let _ = job.done.send(rows);
        }
    });
    send
}

impl<'model> RoutedDecode<'model> {
    pub fn new(model: &'model FlashNext) -> Self {
        let mode = std::env::var("BURN_GGUF_FLASH_LAYER_GRAPH");
        let mut remaining = mode
            .as_deref()
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let supported = crate::kernel::capabilities::client(&model.device)
            .is_some_and(|c| crate::kernel::capabilities::workgroup(&c, 256, 0));
        let direct = supported && (remaining > 0 || mode.as_deref() == Ok("eager"));
        let overlap_shared = std::env::var("BURN_GGUF_FLASH_OVERLAP_SHARED").as_deref() == Ok("1");
        let capture_shared = direct
            && overlap_shared
            && std::env::var("BURN_GGUF_FLASH_SHARED_GRAPH").as_deref() == Ok("1");
        let layers = model
            .blocks
            .iter()
            .enumerate()
            .map(|(layer, block)| {
                if supported
                    && remaining > 0
                    && layer != model.ple_layer
                    && matches!(block.attention, Attention::Recurrent(_))
                {
                    remaining -= 1;
                    LayerExecution::Capture
                } else {
                    LayerExecution::Eager
                }
            })
            .collect();
        Self {
            model,
            direct,
            capture_budget: CaptureBudget::Unlimited,
            overlap_shared,
            defer_graph_shared: capture_shared
                || std::env::var("BURN_GGUF_FLASH_DEFER_GRAPH_SHARED").as_deref() == Ok("1"),
            overlap_snapshots: std::env::var_os("BURN_GGUF_FLASH_OVERLAP_SNAPSHOTS")
                .is_some_and(|value| value == "1"),
            ngrams: (direct
                && std::env::var_os("BURN_GGUF_FLASH_PIPELINE_NGRAM")
                    .is_some_and(|value| value == "1"))
            .then(|| ngram_worker(model)),
            layers,
            shared_graphs: capture_shared.then(|| {
                model
                    .blocks
                    .iter()
                    .map(|_| SharedExecution::Capture)
                    .collect()
            }),
        }
    }

    /// Reclaim temporary prefill pages before a long chat starts decoding.
    /// Previously captured graphs remain usable. Pending captures can be
    /// reconsidered on the next turn, without changing how experts run.
    pub fn prepare_chat_decode(
        &mut self,
        context_rows: usize,
        steps: usize,
        free_gpu_bytes: fn(usize) -> Option<usize>,
        stats: bool,
    ) {
        self.capture_budget = CaptureBudget::Unlimited;
        if context_rows <= super::qsa::DENSE_PREFIX {
            return;
        }
        let dev = &self.model.device;
        let DispatchDevice::Cube(CubeDevice::Cuda(cuda)) = dev.as_dispatch() else {
            return;
        };
        let before = stats.then(|| dev.measure_memory()).flatten();
        let started = std::time::Instant::now();
        dev.memory_cleanup();
        let cleanup_ms = started.elapsed().as_secs_f64() * 1000.0;
        let after = stats.then(|| dev.measure_memory()).flatten();
        let recurrent = self
            .layers
            .iter()
            .filter(|layer| matches!(layer, LayerExecution::Capture))
            .count();
        let shared = self
            .shared_graphs
            .iter()
            .flatten()
            .filter(|layer| matches!(layer, SharedExecution::Capture))
            .count();
        let free = free_gpu_bytes(cuda.index);
        let required = EAGER_HEADROOM + recurrent * RECURRENT_CAPTURE + shared * SHARED_CAPTURE;
        self.capture_budget = if recurrent + shared == 0 {
            CaptureBudget::Unlimited
        } else if steps <= 1 || free.is_none_or(|bytes| bytes < EAGER_HEADROOM + SHARED_CAPTURE) {
            CaptureBudget::Eager
        } else if free.is_some_and(|bytes| bytes >= required) {
            CaptureBudget::Unlimited
        } else {
            CaptureBudget::Bounded {
                gpu: cuda.index,
                available: free.unwrap_or(0),
                until_probe: CAPTURES_PER_PROBE,
                query: free_gpu_bytes,
                stats,
            }
        };
        if stats {
            let reclaimed = before.as_ref().zip(after.as_ref()).map(|(a, b)| {
                a.usage
                    .bytes_reserved
                    .saturating_sub(b.usage.bytes_reserved)
            });
            eprintln!(
                "chat_decode_memory context_rows={context_rows} decode_calls_budget={steps} cleanup_ms={cleanup_ms:.3} pool_in_use_before={:?} pool_in_use_after={:?} pool_reserved_before={:?} pool_reserved_after={:?} pool_released_bytes={reclaimed:?} cuda_free_bytes={free:?} estimated_full_capture_bytes={required} pending_recurrent={recurrent} pending_shared={shared} graph_policy={}",
                before.as_ref().map(|r| r.usage.bytes_in_use),
                after.as_ref().map(|r| r.usage.bytes_in_use),
                before.as_ref().map(|r| r.usage.bytes_reserved),
                after.as_ref().map(|r| r.usage.bytes_reserved),
                self.capture_budget.name()
            );
        }
    }

    pub fn forward(
        &mut self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        batched: bool,
        mut experts: impl FnMut(usize, TensorData, &[Vec<(usize, f32)>]) -> Result<BurnTensor<2>>,
    ) -> Result<BurnTensor<2>> {
        self.forward_with_work(tokens, cache, batched, |layer, input, routes, work| {
            if let Some(work) = work {
                work()?;
            }
            experts(layer, input, routes)
        })
    }

    /// For an eager decode layer, let the transport submit the shared expert
    /// on this thread while its routed requests are pending.
    pub fn forward_with_work(
        &mut self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        batched: bool,
        mut experts: impl FnMut(
            usize,
            TensorData,
            &[Vec<(usize, f32)>],
            LocalWork<'_>,
        ) -> Result<BurnTensor<2>>,
    ) -> Result<BurnTensor<2>> {
        if let [token] = tokens
            && self.direct
            && !cache.ids.is_empty()
        {
            return self.decode(*token, cache, &mut experts);
        }
        self.model
            .prefill_routed_host(tokens, cache, batched, |layer, input, routes| {
                experts(layer, input, routes, None)
            })
    }

    fn decode(
        &mut self,
        token: u32,
        cache: &mut FlashNextCache,
        experts: ExpertSum<'_>,
    ) -> Result<BurnTensor<2>> {
        let model = self.model;
        let position = cache.position()?;
        ensure!(position < model.context, "context exceeded");
        let mut lookup = if let Some(ngrams) = &self.ngrams {
            let (done, receive) = mpsc::sync_channel(1);
            let recent = &cache.ids[position.saturating_sub(2)..];
            let mut history = [0; 2];
            history[..recent.len()].copy_from_slice(recent);
            ngrams
                .send(NgramJob {
                    history,
                    valid: recent.len(),
                    token,
                    done,
                })
                .map_err(|_| anyhow::anyhow!("n-gram lookup worker stopped"))?;
            Some(receive)
        } else {
            None
        };
        let mut ple = None;
        let mut hidden = model.embedding(token)?;
        let mut next = cache.working_state();
        next.ids.push(token);
        for (layer, block) in model.blocks.iter().enumerate() {
            let mut pending_state = None;
            let execution = &mut self.layers[layer];
            if matches!(execution, LayerExecution::Capture)
                && let Some(State::Recurrent(history, recurrent)) = &next.states[layer]
                && self.capture_budget.permit(RECURRENT_CAPTURE)
            {
                *execution = LayerExecution::Graph(Box::new(LayerGraph::new(
                    layer,
                    block,
                    &model.device,
                    history,
                    recurrent,
                    self.overlap_shared && self.defer_graph_shared,
                )));
            }
            let (residual, inject, logits, input, shared) = if let LayerExecution::Graph(graph) =
                execution
            {
                let Some(State::Recurrent(history, recurrent)) = next.states[layer].take() else {
                    unreachable!("the chosen graph layer has a recurrent cache");
                };
                let output = graph.run(hidden, history, recurrent)?;
                // Each FlashNextCache remains an independent snapshot. The
                // replay buffers must stay private to this session.
                let history = output.history.clone();
                let recurrent = output.recurrent.clone();
                let values = (
                    output.residual.clone(),
                    output.inject.clone(),
                    output.logits.clone(),
                    output.input.clone(),
                    output.shared.clone(),
                );
                let hardware = graph.graph.as_ref().unwrap().is_hardware();
                if self.overlap_snapshots && hardware {
                    pending_state = Some((history, recurrent));
                } else {
                    next.states[layer] =
                        Some(State::Recurrent(snapshot(history), snapshot(recurrent)));
                }
                if !hardware {
                    *execution = LayerExecution::Eager;
                }
                values
            } else {
                let (residual, input, inject) = if layer == model.ple_layer && self.ngrams.is_some()
                {
                    let (key, value) = match ple.take() {
                        Some(projections) => projections,
                        None => {
                            let rows = lookup
                                .take()
                                .context("n-gram projections were not submitted")?
                                .recv()??;
                            model.ple.project(&rows, &model.device)
                        }
                    };
                    let h = model
                        .ple
                        .apply_projected(key, || value, hidden, &mut next.ple);
                    let kv_capacity = next.kv_capacity(position + 1, model.context);
                    block.before_ffn(h, &mut next.states[layer], position, kv_capacity)?
                } else {
                    model.before_experts(layer, position, hidden, &mut next)?
                };
                let (logits, shared) = if self.overlap_shared {
                    (block.router.apply(input.clone()), None)
                } else {
                    let (logits, shared) = block.router_shared(input.clone());
                    (logits, Some(shared))
                };
                (residual, inject, logits, input, shared)
            };
            let mut shared = shared;
            let mut pending_shared = shared.is_none().then(|| input.clone());
            let (logits, input) = read_route_host(logits, input)?;
            let selected = [routes(logits.as_slice::<f32>()?, layer)?];
            let ready_ple = match lookup.as_ref().map(mpsc::Receiver::try_recv) {
                Some(Ok(rows)) => {
                    lookup = None;
                    Some(rows?)
                }
                Some(Err(mpsc::TryRecvError::Disconnected)) => {
                    anyhow::bail!("n-gram lookup worker stopped");
                }
                _ => None,
            };
            let routed =
                if pending_shared.is_some() || pending_state.is_some() || ready_ple.is_some() {
                    let mut ready_ple = ready_ple;
                    let mut launch = || {
                        if let Some(input) = pending_shared.take() {
                            shared = Some(match &mut self.shared_graphs {
                                Some(graphs)
                                    if !matches!(graphs[layer], SharedExecution::Capture)
                                        || self.capture_budget.permit(SHARED_CAPTURE) =>
                                {
                                    graphs[layer].run(layer, block, input)?
                                }
                                _ => block.shared(input),
                            });
                        }
                        if let Some((history, recurrent)) = pending_state.take() {
                            next.states[layer] =
                                Some(State::Recurrent(snapshot(history), snapshot(recurrent)));
                        }
                        if let Some(rows) = ready_ple.take() {
                            ple = Some(model.ple.project(&rows, &model.device));
                        }
                        model.device.flush()?;
                        Ok(())
                    };
                    experts(layer, input, &selected, Some(&mut launch))?
                } else {
                    experts(layer, input, &selected, None)?
                };
            ensure!(
                pending_state.is_none(),
                "recurrent state snapshot was not submitted"
            );
            let shared =
                shared.ok_or_else(|| anyhow::anyhow!("shared expert was not submitted"))?;
            ensure!(
                routed.dims() == shared.dims(),
                "invalid routed output at layer {layer}"
            );
            hidden = residual + (shared + routed) * inject;
        }
        let logits = model.readout(hidden);
        *cache = next;
        Ok(logits)
    }
}

impl Drop for RoutedDecode<'_> {
    fn drop(&mut self) {
        // A failed forward can abandon a queued replay before its output is read.
        if self.shared_graphs.is_some() {
            let _ = self.model.device.sync();
        }
    }
}

// Long Flash-Next runs requested individual pool pages of 145 MiB for decode
// and 65 MiB during capture. Keep room for eager work and remeasure between
// small groups of captures; these estimates do not reserve any memory.
const EAGER_HEADROOM: usize = 512 << 20;
const RECURRENT_CAPTURE: usize = 96 << 20;
const SHARED_CAPTURE: usize = 16 << 20;
const CAPTURES_PER_PROBE: usize = 2;

enum CaptureBudget {
    Unlimited,
    Eager,
    Bounded {
        gpu: usize,
        available: usize,
        until_probe: usize,
        query: fn(usize) -> Option<usize>,
        stats: bool,
    },
}

impl CaptureBudget {
    fn name(&self) -> &'static str {
        match self {
            Self::Unlimited => "configured",
            Self::Eager => "eager",
            Self::Bounded { .. } => "bounded",
        }
    }

    fn permit(&mut self, estimate: usize) -> bool {
        let Self::Bounded {
            gpu,
            available,
            until_probe,
            query,
            stats,
        } = self
        else {
            return matches!(self, Self::Unlimited);
        };
        if *until_probe == 0 || *available < EAGER_HEADROOM + estimate {
            *available = query(*gpu).unwrap_or(0);
            *until_probe = CAPTURES_PER_PROBE;
        }
        if *available < EAGER_HEADROOM + estimate {
            if *stats {
                eprintln!(
                    "chat_graph_capture_limit cuda_free_bytes={available} eager_headroom_bytes={EAGER_HEADROOM} next_graph_estimate_bytes={estimate}"
                );
            }
            *self = Self::Eager;
            return false;
        }
        *available -= estimate;
        *until_probe -= 1;
        true
    }
}

#[cfg(test)]
mod capture_budget_tests {
    use super::*;

    #[test]
    fn declining_free_memory_stops_new_captures_for_the_turn() {
        let mut budget = CaptureBudget::Bounded {
            gpu: 0,
            available: EAGER_HEADROOM + RECURRENT_CAPTURE * 3,
            until_probe: CAPTURES_PER_PROBE,
            query: |_| Some(EAGER_HEADROOM),
            stats: false,
        };
        assert!(budget.permit(RECURRENT_CAPTURE));
        assert!(budget.permit(SHARED_CAPTURE));
        assert!(!budget.permit(RECURRENT_CAPTURE));
        assert!(matches!(budget, CaptureBudget::Eager));
        assert!(!budget.permit(SHARED_CAPTURE));
    }

    #[test]
    fn remeasurement_can_extend_the_estimated_budget() {
        let mut budget = CaptureBudget::Bounded {
            gpu: 0,
            available: EAGER_HEADROOM,
            until_probe: 1,
            query: |_| Some(EAGER_HEADROOM + RECURRENT_CAPTURE),
            stats: false,
        };
        assert!(budget.permit(RECURRENT_CAPTURE));
        assert!(budget.permit(RECURRENT_CAPTURE));
    }
}

type CapturedShared<'model> = Graph<BurnTensor<2>, Box<dyn FnMut() -> BurnTensor<2> + 'model>>;

enum SharedExecution<'model> {
    Eager,
    Capture,
    Replay {
        input: BurnTensor<2>,
        stream: StreamId,
        graph: Box<CapturedShared<'model>>,
    },
}

impl<'model> SharedExecution<'model> {
    fn run(
        &mut self,
        layer: usize,
        block: &'model Block,
        activation: BurnTensor<2>,
    ) -> Result<BurnTensor<2>> {
        match self {
            Self::Eager => Ok(block.shared(activation)),
            Self::Capture => {
                let input = snapshot(activation);
                let source = input.clone();
                let work: Box<dyn FnMut() -> BurnTensor<2> + 'model> =
                    Box::new(move || block.shared(source.clone()));
                let graph = capture(&input.device(), work);
                let output = graph.output().clone();
                if let Some(error) = graph.capture_error() {
                    eprintln!("flash_next_shared_graph layer={layer} capture_failed={error:?}");
                    *self = Self::Eager;
                } else {
                    eprintln!("flash_next_shared_graph layer={layer} captured=true");
                    *self = Self::Replay {
                        input,
                        stream: StreamId::current(),
                        graph: Box::new(graph),
                    };
                }
                Ok(output)
            }
            Self::Replay {
                input,
                stream,
                graph,
            } => {
                ensure!(
                    *stream == StreamId::current(),
                    "shared graph moved to another stream"
                );
                *input = copy_into(activation, input.clone());
                // The graph owns its input and output, and borrows weights for the
                // decoder's lifetime. Decode consumes the output on this stream
                // before the next token can replay this layer. No cache retains it.
                Ok(unsafe { graph.replay() }.clone())
            }
        }
    }
}

struct LayerOutput {
    history: BurnTensor<2>,
    recurrent: BurnTensor<3>,
    residual: BurnTensor<2>,
    inject: BurnTensor<2>,
    logits: BurnTensor<2>,
    input: BurnTensor<2>,
    shared: Option<BurnTensor<2>>,
}

type Captured<'model> = Graph<LayerOutput, Box<dyn FnMut() -> LayerOutput + 'model>>;

struct LayerGraph<'model> {
    graph: Option<Captured<'model>>,
    layer: usize,
    block: &'model Block,
    stream: StreamId,
    hidden: BurnTensor<2>,
    history: BurnTensor<2>,
    recurrent: BurnTensor<3>,
    defer_shared: bool,
    replays: usize,
}

impl<'model> LayerGraph<'model> {
    fn new(
        layer: usize,
        block: &'model Block,
        device: &Device,
        history: &BurnTensor<2>,
        recurrent: &BurnTensor<3>,
        defer_shared: bool,
    ) -> Self {
        Self {
            graph: None,
            layer,
            block,
            stream: StreamId::current(),
            hidden: BurnTensor::empty([4, 2560], device),
            history: BurnTensor::empty(history.dims(), device),
            recurrent: BurnTensor::empty(recurrent.dims(), device),
            defer_shared,
            replays: 0,
        }
    }

    fn run(
        &mut self,
        hidden: BurnTensor<2>,
        history: BurnTensor<2>,
        recurrent: BurnTensor<3>,
    ) -> Result<&LayerOutput> {
        ensure!(
            StreamId::current() == self.stream,
            "Flash-Next graph moved to another stream"
        );
        self.hidden = copy_into(hidden, self.hidden.clone());
        self.history = copy_into(history, self.history.clone());
        self.recurrent = copy_into(recurrent, self.recurrent.clone());
        if self.graph.is_none() {
            let (hidden, history, recurrent) = (
                self.hidden.clone(),
                self.history.clone(),
                self.recurrent.clone(),
            );
            let block = self.block;
            let defer_shared = self.defer_shared;
            let work: Box<dyn FnMut() -> LayerOutput + 'model> = Box::new(move || {
                let mut state = Some(State::Recurrent(history.clone(), recurrent.clone()));
                // The recurrent path never reads the position or context.
                let (residual, input, inject) =
                    block.before_ffn(hidden.clone(), &mut state, 0, 0).unwrap();
                let (logits, shared) = if defer_shared {
                    (block.router.apply(input.clone()), None)
                } else {
                    let (logits, shared) = block.router_shared(input.clone());
                    (logits, Some(shared))
                };
                let Some(State::Recurrent(history, recurrent)) = state else {
                    unreachable!("a recurrent block produces recurrent state");
                };
                LayerOutput {
                    history,
                    recurrent,
                    residual,
                    inject,
                    logits,
                    input,
                    shared,
                }
            });
            let graph = capture(&self.hidden.device(), work);
            if let Some(error) = graph.capture_error() {
                eprintln!(
                    "flash_next_layer_graph layer={} capture_failed={error:?}",
                    self.layer
                );
            } else {
                eprintln!("flash_next_layer_graph layer={} captured=true", self.layer);
            }
            return Ok(self.graph.insert(graph).output());
        }
        let graph = self.graph.as_mut().unwrap();
        self.replays += usize::from(graph.is_hardware());
        // The closure owns the inputs, the session borrows the model weights,
        // and all refreshes, reads and downstream consumers use this stream.
        Ok(unsafe { graph.replay() })
    }
}

impl Drop for LayerGraph<'_> {
    fn drop(&mut self) {
        let _ = self.hidden.device().sync();
        eprintln!(
            "flash_next_layer_graph layer={} hardware_replays={}",
            self.layer, self.replays
        );
    }
}

pub(super) fn snapshot<const D: usize>(source: BurnTensor<D>) -> BurnTensor<D> {
    let target = BurnTensor::empty(source.dims(), &source.device());
    copy_into(source, target)
}

pub(super) fn copy_into<const D: usize>(
    source: BurnTensor<D>,
    target: BurnTensor<D>,
) -> BurnTensor<D> {
    let dims = target.dims();
    let len: usize = dims.iter().product();
    BurnTensor::<1>::from_dispatch(Dispatch::flash_graph_copy(
        source.reshape([len]).into_dispatch(),
        target.reshape([len]).into_dispatch(),
    ))
    .reshape(dims)
}

#[backend_extension(Cube, Fusion)]
trait GraphCopy: burn::backend::Backend {
    #[fusion(dtype = target, shape = target)]
    fn flash_graph_copy(source: FloatTensor<Self>, target: FloatTensor<Self>) -> FloatTensor<Self>;
}

impl GraphCopy for CubeBackend {
    fn flash_graph_copy(source: CubeTensor, target: CubeTensor) -> CubeTensor {
        let source = into_contiguous(source);
        let len = source.meta.shape()[0];
        unsafe {
            copy_elements::launch_unchecked(
                &source.client,
                CubeCount::Static(len.div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                source.clone().into_tensor_arg(),
                target.clone().into_tensor_arg(),
                len,
            );
        }
        target
    }
}

#[cube(launch_unchecked)]
fn copy_elements(source: &Tensor<f32>, target: &mut Tensor<f32>, #[comptime] len: usize) {
    let i = ABSOLUTE_POS as usize;
    if i < len {
        target[i] = source[i];
    }
}
