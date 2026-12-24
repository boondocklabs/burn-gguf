//! Single-stream CUDA replay through the dense prefix. Planning may write the
//! current KV slot repeatedly, but only committed steps advance recurrent state.
use super::super::{
    Attention, FlashNextCache, State,
    decode_graph::{copy_into, snapshot},
    row,
};
use super::{Qwen4, VOCAB, WIDTH, decode};
use crate::{DecoderModel, TextSession, kernel::attention as attn, model::decoder, target::Target};
use anyhow::{Result, ensure};
use burn::{
    backend::{Backend, BackendGraph, Dispatch},
    tensor::{Device, Int, IntDType, Tensor, activation},
};
use cubecl_environment::stream::StreamId;

// The initial KV allocation fits this many rows without a resize.
const LIMIT: usize = 2048;
const _: () = assert!(LIMIT <= super::super::qsa::DENSE_PREFIX);

pub(super) fn supported(device: &Device) -> bool {
    Target::of(device) == Target::Cuda && !device.is_autodiff()
}

struct Inputs {
    token: Tensor<2, Int>,
    position: Tensor<1, Int>,
    features: Tensor<2>,
    stream: StreamId,
}

struct Outputs {
    logits: Tensor<2>,
    recurrent: Vec<(Tensor<2>, Tensor<3>)>,
    ple: Tensor<2>,
    keys: Tensor<2>,
}

pub struct Qwen4Session<'a> {
    graph: Option<(BackendGraph<Dispatch>, Outputs)>,
    inputs: Option<Inputs>,
    model: &'a Qwen4,
    cache: FlashNextCache,
    // Pool these in one batch if we transition to sparse attention.
    keys: Vec<Tensor<2>>,
    replays: usize,
    warmups: usize,
}

impl Qwen4 {
    /// Fork a prompt for single-stream decoding. Graph writes are private to this session.
    pub fn session(&self, cache: FlashNextCache) -> Qwen4Session<'_> {
        Qwen4Session {
            model: self,
            cache,
            graph: None,
            inputs: None,
            keys: vec![],
            replays: 0,
            warmups: 0,
        }
    }
}

impl Qwen4Session<'_> {
    pub fn replays(&self) -> usize {
        self.replays
    }
    pub fn position(&self) -> usize {
        self.cache.ids.len()
    }

    fn prepare(&mut self) {
        let d = &self.model.core.device;
        let position = self.cache.ids.len();
        for state in self.cache.states.iter_mut().flatten() {
            match state {
                State::Recurrent(h, s) => {
                    *h = snapshot(h.clone());
                    *s = snapshot(s.clone());
                }
                State::Full(k, v, _) => {
                    // Graph replay writes in place. Detach both caches from
                    // the prompt snapshot while preserving their storage type.
                    (*k, *v) = attn::cache_resize(k.clone(), v.clone(), k.dims()[2], position);
                }
            }
        }
        for h in &mut self.cache.ple {
            *h = snapshot(h.clone());
        }
        while self.cache.ple.len() < 9 {
            self.cache.ple.push_front(Tensor::zeros([4 * WIDTH, 1], d));
        }
        self.inputs = Some(Inputs {
            token: Tensor::<2, Int>::from_data([[0i32]], d).cast(IntDType::I32),
            position: Tensor::<1, Int>::from_data([0i32], d).cast(IntDType::I32),
            features: Tensor::empty([1, WIDTH + 64], d),
            stream: StreamId::current(),
        });
    }

    fn forward(&self) -> Outputs {
        let input = self.inputs.as_ref().unwrap();
        let core = &self.model.core;
        let mut h = self
            .model
            .embedding
            .embedding(input.token.clone())
            .reshape([1, WIDTH])
            .expand([4, WIDTH]);
        let mut history = self.cache.ple.clone();
        let mut recurrent = vec![];
        let mut keys = vec![];
        let cos = input.features.clone().slice([0..1, WIDTH..WIDTH + 32]);
        let sin = input.features.clone().slice([0..1, WIDTH + 32..WIDTH + 64]);
        let rotate = |x: Tensor<2>| {
            let n = x.dims()[0];
            attn::apply_partial_rotary(
                x.reshape([1, 1, n, 256]),
                cos.clone().reshape([1, 1, 1, 32]),
                sin.clone().reshape([1, 1, 1, 32]),
            )
            .reshape([1, 1, n * 256])
        };
        for (l, b) in core.blocks.iter().enumerate() {
            if l == core.ple_layer {
                let e = input.features.clone().slice([0..1, 0..WIDTH]);
                h = core.ple.apply_projected(
                    core.ple.key(e.clone()),
                    || core.ple.value.apply(e),
                    h,
                    &mut history,
                );
            }
            let (x, inject) = b.am.mix(h.clone());
            let mut state = self.cache.states[l].clone();
            let y = match (&b.attention, &state) {
                (Attention::Full(m), Some(State::Full(kv_k, kv_v, _))) => {
                    let (q, k, g) = m.project_qk(&x, 0);
                    let v = m.v.apply(x.clone()).reshape([1, 1, 512]);
                    keys.push(m.indexer.as_ref().unwrap().project_keys(x));
                    let (k, v) = attn::graph_cache_write(
                        rotate(k),
                        v,
                        kv_k.clone(),
                        kv_v.clone(),
                        input.position.clone(),
                        0.,
                    );
                    let y = attn::graph_attention(
                        rotate(q),
                        k,
                        v,
                        input.position.clone(),
                        16,
                        2,
                        256,
                        LIMIT,
                        0,
                    );
                    m.out.apply(y.reshape([1, 4096]) * activation::sigmoid(g))
                }
                (Attention::Recurrent(_), Some(State::Recurrent(..))) => {
                    let y = b
                        .attention
                        .apply(x, &mut state, 0, 0)
                        .expect("recurrent layer");
                    let Some(State::Recurrent(hist, s)) = state else {
                        unreachable!()
                    };
                    recurrent.push((hist, s));
                    y
                }
                _ => unreachable!(),
            };
            h = h + y * inject.unwrap();
            let (x, inject) = b.fm.mix(h.clone());
            let (logits, shared) = b.router_shared(x.clone());
            h = h + (shared + self.model.experts[l].apply(x, logits)) * inject.unwrap();
        }
        Outputs {
            logits: core.readout(h),
            ple: history.pop_back().unwrap(),
            recurrent,
            keys: Tensor::cat(keys, 0),
        }
    }

    fn commit_step(&mut self, token: u32, out: &Outputs) -> Result<Vec<f32>> {
        let mut updates = out.recurrent.iter();
        for state in self.cache.states.iter_mut().flatten() {
            if let State::Recurrent(h, s) = state {
                let (nh, ns) = updates.next().unwrap();
                *h = copy_into(nh.clone(), h.clone());
                *s = copy_into(ns.clone(), s.clone());
            }
        }
        for i in 0..9 {
            let next = self.cache.ple.get(i + 1).unwrap_or(&out.ple).clone();
            self.cache.ple[i] = copy_into(next, self.cache.ple[i].clone());
        }
        self.keys.push(snapshot(out.keys.clone()));
        self.cache.ids.push(token);
        Ok(out.logits.clone().try_into_data()?.try_to_vec::<f32>()?)
    }

    fn finish_graph(&mut self) -> Result<()> {
        if self.inputs.is_none() {
            return Ok(());
        }
        self.model.core.device.sync()?;
        self.graph = None;
        self.inputs = None;
        self.warmups = 0;
        let n = self.keys.len();
        if n == 0 {
            return Ok(());
        }
        let start = self.position() - n;
        let keys = Tensor::stack::<3>(std::mem::take(&mut self.keys), 0);
        let mut i = 0;
        for (b, state) in self.model.core.blocks.iter().zip(&mut self.cache.states) {
            if let (Attention::Full(m), Some(State::Full(_, _, index))) = (&b.attention, state) {
                let layer = keys
                    .clone()
                    .slice([0..n, i..i + 1, 0..128])
                    .reshape([n, 128]);
                m.indexer.as_ref().unwrap().append_keys(layer, start, index);
                i += 1;
            }
        }
        Ok(())
    }
}

impl TextSession for Qwen4Session<'_> {
    fn prefill(&mut self, ids: &[u32]) -> Result<Tensor<3>> {
        self.finish_graph()?;
        self.model.append(
            decoder::tokens(ids, &self.model.core.device)?,
            &mut self.cache,
        )
    }
    fn prefill_without_logits(&mut self, ids: &[u32]) -> Result<()> {
        self.finish_graph()?;
        self.model.append_without_logits(
            decoder::tokens(ids, &self.model.core.device)?,
            &mut self.cache,
        )
    }
    fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        ensure!((token as usize) < VOCAB, "invalid Qwen4 token");
        let core = &self.model.core;
        let d = &core.device;
        let pos = self.position();
        if pos == 0 || pos >= LIMIT || !supported(d) {
            self.finish_graph()?;
            return Ok(self
                .model
                .append(decoder::tokens(&[token], d)?, &mut self.cache)?
                .try_into_data()?
                .try_to_vec::<f32>()?);
        }
        if self.inputs.is_none() {
            self.prepare();
        }
        let input = self.inputs.as_mut().unwrap();
        ensure!(
            input.stream == StreamId::current(),
            "Qwen4 graph requires one stream"
        );
        (input.token, input.position) =
            attn::refresh_inputs(input.token.clone(), input.position.clone(), token, pos);
        let mut features = decode(&core.ple.ngrams(&core.weights, &self.cache.ids, &[token])?);
        let (cos, sin) = attn::partial_angles(1, 64, pos, 1, 1e7);
        features.extend(cos);
        features.extend(sin);
        input.features = copy_into(row(features, d), input.features.clone());
        if self.warmups < 2 {
            let output = self.forward();
            self.warmups += 1;
            return self.commit_step(token, &output);
        }
        if self.graph.is_none() {
            d.sync()?;
            self.graph = Some(decoder::capture_step(d, || self.forward())?);
        }
        let (graph, out) = self.graph.take().unwrap();
        // SAFETY: all mutable buffers were detached before capture, the model
        // remains borrowed, and readback completes before the next refresh.
        unsafe {
            Dispatch::graph_replay(d.as_dispatch(), &graph)?;
        }
        self.replays += 1;
        let result = self.commit_step(token, &out);
        self.graph = Some((graph, out));
        result
    }
}
