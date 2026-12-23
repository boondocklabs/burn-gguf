//! Owned decode session: stable token/position/KV buffers and bounded CubeCL graph replay.
use super::{NorthCache, NorthMiniCode};
use crate::kernel::attention;
use crate::model::{
    Model,
    decoder::{DecoderModel, TextSession, tokens},
};
use burn::{
    backend::{Backend, BackendGraph, Dispatch},
    tensor::{Device, Int, IntDType, Tensor},
};

pub(super) fn graph_bound(position: usize, context_hint: usize) -> usize {
    let end = context_hint.min(position.saturating_add(1024));
    if end > position {
        end
    } else {
        (position / 256 + 1) * 256
    }
}

/// A single-sequence session owns mutable graph inputs and returns host logits, so callers
/// cannot alias buffers while a later replay overwrites them. Model weights are
/// borrowed for the session lifetime; temporary capture allocations are retained
/// by the runtime's graph memory window. Sessions are used serially on one device.
pub struct NorthDecodeSession<'a> {
    // Destroy the captured graph before releasing any of its buffers.
    graph: Option<BackendGraph<Dispatch>>,
    logits: Option<Tensor<3>>,
    model: &'a NorthMiniCode,
    cache: NorthCache,
    // Only caches supplied by an outside caller can alias a snapshot.
    needs_detach: bool,
    token: Tensor<2, Int>,
    positions: Tensor<1, Int>,
    device: Device,
    bound: usize,
    context_hint: usize,
    warmups_done: usize,
    steady_replays: usize,
    steady_replay_seconds: f64,
    pub captures: usize,
    pub replays: usize,
    pub warmup_tokens: usize,
    pub replay_seconds: f64,
    pub setup_seconds: f64,
    pub cache_seconds: f64,
    pub warmup_seconds: f64,
    pub capture_seconds: f64,
}
impl<'a> NorthDecodeSession<'a> {
    pub fn new(model: &'a NorthMiniCode, cache: NorthCache, device: &Device) -> Self {
        Self {
            graph: None,
            logits: None,
            model,
            needs_detach: cache.layers.iter().any(Option::is_some),
            cache,
            token: Tensor::<2, Int>::from_data([[0i32]], device).cast(IntDType::I32),
            positions: Tensor::<1, Int>::from_data([0i32], device).cast(IntDType::I32),
            device: device.clone(),
            bound: 0,
            context_hint: 0,
            warmups_done: 0,
            steady_replays: 0,
            steady_replay_seconds: 0.0,
            captures: 0,
            replays: 0,
            warmup_tokens: 0,
            replay_seconds: 0.0,
            setup_seconds: 0.0,
            cache_seconds: 0.0,
            warmup_seconds: 0.0,
            capture_seconds: 0.0,
        }
    }
    /// Reserve a capture bucket for a known end position. Limit lookahead to
    /// 1024 tokens so very large generation limits cannot force huge initial
    /// KV allocations or excessive empty attention partitions.
    pub fn with_context_hint(mut self, end_position: usize) -> Self {
        assert_eq!(
            self.warmup_tokens, 0,
            "set the context hint before decoding"
        );
        self.context_hint = end_position;
        self
    }
    pub fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        self.step_with(token, |t| Ok(t.try_to_data()?.try_to_vec::<f32>()?))
    }
    fn step_with<T>(
        &mut self,
        token: u32,
        consume: impl FnOnce(Tensor<3>) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        if !self.model.uses_graphs(&self.device) {
            let token = Tensor::<2, Int>::from_data([[i32::try_from(token)?]], &self.device);
            return consume(
                self.model
                    .forward_cached(token, &self.device, &mut self.cache),
            );
        }

        let step_start = std::time::Instant::now();
        let setup_before = self.setup_seconds;
        let position = self.cache.position;
        anyhow::ensure!(position < i32::MAX as usize, "decode position exceeds i32");
        (self.token, self.positions) =
            attention::refresh_inputs(self.token.clone(), self.positions.clone(), token, position);
        if position >= self.bound {
            anyhow::ensure!(
                self.cache.layers.iter().all(Option::is_some),
                "prefill the cache before graph decode"
            );
            let setup_start = std::time::Instant::now();
            self.device.sync()?;
            self.graph = None;
            self.logits = None;
            self.warmups_done = 0;
            self.bound = graph_bound(position, self.context_hint);
            let phase_start = std::time::Instant::now();
            self.model.prepare_graph_cache(
                &mut self.cache,
                self.positions.clone(),
                self.bound,
                self.needs_detach,
            );
            self.needs_detach = false;
            self.cache_seconds += phase_start.elapsed().as_secs_f64();
            self.setup_seconds += setup_start.elapsed().as_secs_f64();
        }
        if self.graph.is_none() && self.warmups_done < 2 {
            // Compile and tune with real decode inputs before planning the
            // capture. Readback drains Fusion and returns each result.
            let warmup_start = std::time::Instant::now();
            let output =
                self.model
                    .forward_cached(self.token.clone(), &self.device, &mut self.cache);
            let data = consume(output)?;
            self.warmup_seconds += warmup_start.elapsed().as_secs_f64();
            self.warmups_done += 1;
            self.warmup_tokens += 1;
            return Ok(data);
        }
        let first_replay = self.graph.is_none();
        if first_replay {
            let capture_start = std::time::Instant::now();
            let (graph, logits) = self.capture_step()?;
            self.logits = Some(logits);
            self.graph = Some(graph);
            let capture_seconds = capture_start.elapsed().as_secs_f64();
            self.capture_seconds += capture_seconds;
            self.captures += 1;
            self.setup_seconds += capture_seconds;
        }
        // Safety: the session exclusively owns mutable input/KV/output buffers;
        // model weights outlive it. Refreshes execute on Fusion's capture stream,
        // and this synchronous read completes replay before any buffer is reused.
        unsafe {
            Dispatch::graph_replay(self.device.as_dispatch(), self.graph.as_ref().unwrap())?;
        }
        self.replays += 1;
        self.cache.position = position + 1;
        let data = consume(self.logits.as_ref().unwrap().clone())?;
        let replay_seconds =
            step_start.elapsed().as_secs_f64() - (self.setup_seconds - setup_before);
        self.replay_seconds += replay_seconds;
        // The first replay can still wait on the executable's graph upload.
        if !first_replay {
            self.steady_replays += 1;
            self.steady_replay_seconds += replay_seconds;
        }
        Ok(data)
    }

    /// Leave single-token graph mode before appending a prompt chunk. Replay
    /// advances the device buffers and the session cursor, but skips the Rust
    /// code that normally updates each layer's ring metadata.
    fn resume_prefill(&mut self, position: usize) -> anyhow::Result<()> {
        if self.bound == 0 {
            return Ok(());
        }
        self.device.sync()?;
        self.graph = None;
        self.logits = None;
        // Keep the ring allocations even if a template rewrote the suffix.
        // Subsequent appends overwrite discarded slots before reading them.
        self.cache.position = position;
        for layer in self.cache.layers.iter_mut().flatten() {
            // graph_keys is the smaller of the capture bound and the window.
            // The cursor cannot exceed the bound, even during eager warm-up.
            layer.end = position;
            layer.start = layer.start.max(layer.end.saturating_sub(layer.graph_keys));
            layer.len = layer.end - layer.start;
            layer.graph_position = None;
            layer.graph_keys = 0;
        }
        self.bound = 0;
        self.steady_replays = 0;
        self.steady_replay_seconds = 0.0;
        Ok(())
    }

    fn capture_step(&self) -> anyhow::Result<(BackendGraph<Dispatch>, Tensor<3>)> {
        crate::model::decoder::capture_step(&self.device, || {
            // Only replay advances the live cache.
            self.model
                .forward_cached(self.token.clone(), &self.device, &mut self.cache.clone())
        })
    }
}

impl TextSession for NorthDecodeSession<'_> {
    fn supports_continuation(&self) -> bool {
        true
    }

    fn prefill(&mut self, ids: &[u32]) -> anyhow::Result<Tensor<3>> {
        let ids = tokens(ids, &self.device)?;
        self.resume_prefill(self.cache.position)?;
        self.model.append(ids, &mut self.cache)
    }

    fn prefill_without_logits(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        let ids = tokens(ids, &self.device)?;
        self.resume_prefill(self.cache.position)?;
        self.model.append_without_logits(ids, &mut self.cache)
    }

    fn rewind(&mut self, position: usize) -> bool {
        if self.bound == 0 || position >= self.cache.position {
            return self.cache.rewind(position);
        }
        // Reject unavailable prefixes before disturbing a live graph.
        if position == 0
            || self
                .cache
                .layers
                .iter()
                .flatten()
                .any(|layer| layer.start != 0 || self.cache.position > layer.graph_keys)
        {
            return false;
        }
        self.resume_prefill(position).is_ok()
    }

    fn decode(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(self.cache.position > 0, "prefill before decoding");
        anyhow::ensure!(
            self.cache.position < self.model.model_info().context,
            "context exceeded"
        );
        let _ = i32::try_from(token)?;
        self.step(token)
    }

    fn decode_with(
        &mut self,
        token: u32,
        consume: &mut dyn FnMut(Tensor<3>) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.cache.position > 0 && self.cache.position < self.model.model_info().context,
            "invalid decode position"
        );
        self.step_with(token, consume)
    }
    fn steady_decode_rate(&self) -> Option<f64> {
        (self.steady_replay_seconds > 0.0)
            .then(|| self.steady_replays as f64 / self.steady_replay_seconds)
    }
}

impl Drop for NorthDecodeSession<'_> {
    fn drop(&mut self) {
        // Drain replay before graph-owned memory can be recycled by another run.
        let _ = self.device.sync();
        self.graph = None;
    }
}

#[cfg(all(
    test,
    any(feature = "cuda", all(feature = "metal", target_os = "macos"))
))]
mod tests {
    use super::*;
    use crate::{
        loader::GgufLoader,
        model::cohere::{NorthConfig, NorthTensorCores},
    };
    use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA FP8 tensor cores and NORTH_GGUF"]
    fn graph_decode_matches_eager_after_fp8_prefill_cuda() {
        let device = Device::cuda(0);
        let client = cubecl::Device::cuda(0).unwrap().client();
        if !crate::kernel::supports_matmul_tensor_core_fp8::<cubecl::e4m3>(&client) {
            return;
        }
        let loader = GgufLoader::open(&std::env::var("NORTH_GGUF").unwrap()).unwrap();
        let model = NorthMiniCode::load_with_tensor_cores(
            &loader,
            crate::LoadOptions::default(),
            &device,
            NorthTensorCores::Fp8Prefill,
        )
        .unwrap();
        let pattern = [2u32, 1847, 919, 6439, 16, 290, 2407, 298];
        let prompt = pattern.repeat(8);
        let mut eager = model.new_cache();
        assert!(
            model
                .append(tokens(&prompt, &device).unwrap(), &mut eager)
                .unwrap()
                .to_data()
                .try_to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
        let mut graph = NorthDecodeSession::new(&model, eager.clone(), &device);
        let mut input = Tensor::<2, Int>::from_data([[0i32]], &device).cast(IntDType::I32);
        let mut positions = Tensor::<1, Int>::from_data([0i32], &device).cast(IntDType::I32);
        let bound = graph_bound(eager.position, 0);
        for (step, token) in pattern.into_iter().cycle().take(24).enumerate() {
            (input, positions) = attention::refresh_inputs(input, positions, token, eager.position);
            if step == 0 {
                model.prepare_graph_cache(&mut eager, positions.clone(), bound, true);
            }
            let expected = model
                .forward_cached(input.clone(), &device, &mut eager)
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_eq!(graph.step(token).unwrap(), expected);
            assert_eq!(graph.steady_decode_rate().is_some(), step >= 3);
        }
        assert_eq!(graph.captures, 1);
        assert_eq!(graph.replays, 22);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and NORTH_GGUF"]
    fn graph_decode_matches_eager_half_cache_across_buckets_cuda() {
        check_graph_decode(Device::cuda(0), NorthTensorCores::QuantizedPrefill);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal and NORTH_GGUF"]
    fn graph_decode_matches_eager_half_cache_across_buckets_metal() {
        check_graph_decode(Device::metal(), NorthTensorCores::Off);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and NORTH_GGUF"]
    fn graph_chat_continuation_cuda() {
        check_graph_chat(Device::cuda(0));
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal and NORTH_GGUF"]
    fn graph_chat_continuation_metal() {
        check_graph_chat(Device::metal());
    }

    fn check_graph_chat(device: Device) {
        let loader = GgufLoader::open(&std::env::var("NORTH_GGUF").unwrap()).unwrap();
        let mut config = NorthConfig::from_gguf(&loader).unwrap();
        // Exercise both global and trimmed sliding layers in a few turns.
        config.sliding_window = 16;
        config.kv_cache_f16 = true;
        let mut model = NorthMiniCode::new(config, &device);
        model.load_gguf(&loader, &device).unwrap();
        // Keep this short continuation in one capture bucket so the eager
        // comparison uses the same attention reduction geometry.
        let mut session = model.decoder_session(device.clone(), 24);
        assert!(session.supports_continuation());
        // Rebuild the same history from scratch, using single-token eager
        // appends for generated tokens to match their projection precision.
        let check = |history: &[&[u32]], actual: Tensor<3>| {
            let actual = actual.to_data().try_to_vec::<f32>().unwrap();
            let mut fresh = model.new_cache();
            let (last, prefix) = history.split_last().unwrap();
            for ids in prefix {
                model
                    .append_without_logits(tokens(ids, &device).unwrap(), &mut fresh)
                    .unwrap();
            }
            let expected = model
                .append(tokens(last, &device).unwrap(), &mut fresh)
                .unwrap()
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert_eq!(actual.len(), expected.len());
            let mut error = 0.0f32;
            for (a, b) in actual.iter().zip(expected) {
                assert!(a.is_finite() && b.is_finite());
                error = error.max((a - b).abs());
            }
            eprintln!(
                "{} tokens: maximum continuation logit error {error}",
                fresh.position
            );
            assert!(error < 2e-4);
        };
        let prompt = [2, 1847, 919, 6439, 16, 290];
        session.prefill(&prompt).unwrap().to_data();
        for token in [265, 692, 290, 300, 758] {
            session.decode(token).unwrap();
        }
        assert!(session.steady_decode_rate().is_some());
        assert!(!session.rewind(0));
        assert!(!session.rewind(12));
        assert!(session.steady_decode_rate().is_some());
        // A template edit replaces the final two tokens.
        assert!(session.rewind(9));
        let next = [298, 758];
        check(
            &[&prompt, &[265], &[692], &[290], &next],
            session.prefill(&next).unwrap(),
        );
        assert_eq!(session.steady_decode_rate(), None);
        // Stop during warm-up, then resume with a split prompt.
        session.decode(300).unwrap();
        session.prefill_without_logits(&[6439, 16]).unwrap();
        let suffix = [1847, 919];
        let mut history: Vec<&[u32]> = vec![
            &prompt,
            &[265],
            &[692],
            &[290],
            &next,
            &[300],
            &[6439, 16],
            &suffix,
        ];
        check(&history, session.prefill(&suffix).unwrap());
        for token in [265, 692, 290, 300] {
            session.decode(token).unwrap();
        }
        assert!(session.steady_decode_rate().is_some());
        assert!(!session.rewind(9));
        assert!(session.steady_decode_rate().is_some());
        let final_prompt = [758, 16, 919];
        history.extend_from_slice(&[&[265], &[692], &[290], &[300], &final_prompt]);
        check(&history, session.prefill(&final_prompt).unwrap());
        assert_eq!(session.steady_decode_rate(), None);

        // The next graph test loads a full checkpoint on the same device.
        drop(session);
        drop(model);
        device.sync().unwrap();
        device.memory_cleanup();
    }

    fn check_graph_decode(device: Device, tensor_cores: NorthTensorCores) {
        let mut runtime = CubeClRuntimeConfig::from_current_dir().override_from_env();
        runtime.compilation.cache = true;
        CubeClRuntimeConfig::try_set(runtime);
        let loader = GgufLoader::open(&std::env::var("NORTH_GGUF").unwrap()).unwrap();
        let mut cfg = NorthConfig::from_gguf(&loader).unwrap();
        cfg.kv_cache_f16 = true;
        cfg.execution.tensor_cores = tensor_cores;
        cfg.q8_activations = std::env::var("NORTH_TEST_Q8").is_ok_and(|v| v == "1");
        let mut model = NorthMiniCode::new(cfg, &device);
        model.load_gguf(&loader, &device).unwrap();
        let prompt = Tensor::<2, Int>::from_data(
            [[2i32, 1847, 919, 6439, 16, 290, 2407, 298, 758]],
            &device,
        );
        let mut eager = model.new_cache();
        model.forward_cached(prompt, &device, &mut eager).to_data();
        // Early EOS/token limits can end a request during eager warm-up.
        // A second request on the same device must still work.
        for length in [1, 2] {
            let mut short = NorthDecodeSession::new(&model, eager.clone(), &device);
            for _ in 0..length {
                assert!(short.step(265).unwrap().iter().all(|v| v.is_finite()));
            }
            assert_eq!(short.captures, 0);
            assert_eq!(short.warmup_tokens, length);
            assert_eq!(short.steady_decode_rate(), None);
        }
        // Start one token before a bucket boundary, so the next bucket needs
        // its own warm-up with the resized cache.
        {
            let mut reference = eager.clone();
            model
                .forward_cached(
                    Tensor::<2, Int>::from_data([[265i32; 246]], &device),
                    &device,
                    &mut reference,
                )
                .to_data();
            assert_eq!(reference.position, 255);
            let mut boundary = NorthDecodeSession::new(&model, reference.clone(), &device);
            let mut token = Tensor::<2, Int>::from_data([[0i32]], &device).cast(IntDType::I32);
            let mut positions = Tensor::<1, Int>::from_data([0i32], &device).cast(IntDType::I32);
            let mut bound = 0;
            for _ in 0..4 {
                (token, positions) =
                    attention::refresh_inputs(token, positions, 265, reference.position);
                if reference.position >= bound {
                    bound = (reference.position / 256 + 1) * 256;
                    model.prepare_graph_cache(&mut reference, positions.clone(), bound, true);
                }
                let expected = model
                    .forward_cached(token.clone(), &device, &mut reference)
                    .to_data()
                    .try_to_vec::<f32>()
                    .unwrap();
                let actual = boundary.step(265).unwrap();
                let error = actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(error < 2e-4, "boundary logit error: {error}");
            }
            assert_eq!(boundary.captures, 1);
            assert_eq!(boundary.warmup_tokens, 3);
            assert_eq!(boundary.steady_decode_rate(), None);
        }
        // Share the initial cache to exercise the session's ownership detach.
        let context_hint = std::env::var("NORTH_TEST_GRAPH_CONTEXT")
            .ok()
            .map(|v| v.parse::<usize>().unwrap())
            .unwrap_or(0);
        let mut graph =
            NorthDecodeSession::new(&model, eager.clone(), &device).with_context_hint(context_hint);
        let mut eager_token = Tensor::<2, Int>::from_data([[0i32]], &device);
        let mut eager_positions = Tensor::<1, Int>::from_data([0i32], &device);
        let mut eager_bound = 0;
        let mut expected_captures = 0;
        let mut expected_warmups = 0;
        let mut max_error = 0.0f32;
        let steps = 513;
        let end_position = eager.position + steps;
        for step in 0..steps {
            // Vary tokens independently of logits: the two paths see exactly
            // the same input even if a floating-point tie changes greedy argmax.
            let token = [265u32, 692, 290, 300, 1847, 919, 6439, 758][step % 8];
            (eager_token, eager_positions) =
                attention::refresh_inputs(eager_token, eager_positions, token, eager.position);
            if eager.position >= eager_bound {
                eager_bound = graph_bound(eager.position, context_hint);
                let bucket_steps = eager_bound.min(end_position) - eager.position;
                expected_warmups += bucket_steps.min(2);
                expected_captures += usize::from(bucket_steps > 2);
                model.prepare_graph_cache(&mut eager, eager_positions.clone(), eager_bound, true);
            }
            // Compare identical dynamic-position operations with regular launches.
            let expected = model
                .forward_cached(eager_token.clone(), &device, &mut eager)
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
            let actual = graph.step(token).unwrap();
            let error = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            max_error = max_error.max(error);
            let best = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
            };
            assert_eq!(
                best(&actual),
                best(&expected),
                "argmax mismatch at step {step}"
            );
            assert!(
                error < 2e-4,
                "step {step}, position {}, max logit error {error}",
                eager.position
            );
            if step % 128 == 0 {
                eprintln!("graph/eager step {step}: error {error}");
            }
        }
        eprintln!("maximum graph/eager logit error: {max_error}");
        assert_eq!(graph.captures, expected_captures);
        assert_eq!(graph.warmup_tokens, expected_warmups);
        assert_eq!(graph.replays + graph.warmup_tokens, steps);
        assert_eq!(graph.steady_replays, graph.replays - graph.captures);
    }

    #[test]
    #[ignore = "requires native GPU graph replay"]
    fn north_attention_replay_matches_independent_heads() {
        use burn::tensor::{FloatDType, TensorData};
        #[cfg(feature = "cuda")]
        let device = Device::cuda(0);
        #[cfg(not(feature = "cuda"))]
        let device = Device::metal();
        let data = |len: usize, step: usize| {
            (0..len)
                .map(|i| ((i * step % 251) as f32 - 125.) / 64.)
                .collect::<Vec<_>>()
        };
        let q = Tensor::<3>::from_data(TensorData::new(data(4096, 13), [1, 1, 4096]), &device);
        for (capacity, bound, window, positions) in [
            (16384usize, 8296usize, 0usize, [8247usize, 8191, 8192, 8295]),
            (4103, 4096, 4096, [4094, 4095, 4096, 8319]),
        ] {
            let cache = |step| {
                Tensor::<4>::from_data(
                    TensorData::new(data(4 * capacity * 128, step), [1, 4, capacity, 128]),
                    &device,
                )
                .cast(FloatDType::F16)
            };
            let (k, v) = (cache(29), cache(41));
            let mut token = Tensor::<2, Int>::from_data([[0i32]], &device).cast(IntDType::I32);
            let mut position =
                Tensor::<1, Int>::from_data([positions[0] as i32], &device).cast(IntDType::I32);
            let run = || {
                attention::graph_attention(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    position.clone(),
                    32,
                    4,
                    128,
                    bound,
                    window,
                )
            };
            run().to_data();
            let (graph, output) = crate::model::decoder::capture_step(&device, run).unwrap();
            for pos in positions {
                (token, position) = attention::refresh_inputs(token, position, 0, pos);
                // The input and output buffers live through synchronous readback.
                unsafe {
                    Dispatch::graph_replay(device.as_dispatch(), &graph).unwrap();
                }
                let actual = output.to_data().try_to_vec::<f32>().unwrap();
                let count = (pos + 1).min(bound);
                let expected = attention::gqa(
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    32,
                    4,
                    128,
                    pos,
                    pos + 1 - count,
                    window,
                    count,
                )
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(expected) {
                    assert!(
                        (a - b).abs() < 2e-5,
                        "position {pos}, window {window}: {a} vs {b}"
                    );
                }
            }
        }
    }
}

#[cfg(all(
    test,
    feature = "kernel-bench",
    any(feature = "cuda", all(feature = "metal", target_os = "macos"))
))]
mod merge_bench;
