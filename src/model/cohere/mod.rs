use crate::{
    kernel::attention::{self as kernels, RotaryCache},
    loader::GgufLoader,
    packed::{PackedEmbedding, PackedLinear, PackedWeight, TensorCoreMode},
};
use burn::{
    module::Param,
    nn::{RmsNorm, RmsNormConfig},
    prelude::*,
    tensor::activation,
};
pub mod attention;
pub mod attention_shard;
pub mod decode;
pub mod dspark;
mod lora;
mod prefill;
mod routed;
#[cfg(feature = "north-facet")]
pub mod schema;

use attention::{AttentionCache, NorthAttention};
pub use routed::{NorthKvExchange, NorthRoutedTiming, RoutedNorth};
/// Select the tensor-core paths for packed projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NorthTensorCores {
    #[default]
    Off,
    /// Use FP16 operands with FP32 accumulation before single-token decode.
    Prefill,
    /// Use INT8 tensor cores when supported by the weight format and device.
    /// Other projections use the same fallback as FP16 prefill.
    QuantizedPrefill,
    /// Cache E4M3 operands for eligible dense projections during prefill.
    /// Routed projections use the same Q8 path as QuantizedPrefill.
    Fp8Prefill,
    Projections,
    Experts,
    ExpertsPrefill,
    All,
}

impl NorthTensorCores {
    fn expert_mode(self) -> TensorCoreMode {
        match self {
            Self::Off | Self::Projections => TensorCoreMode::Off,
            Self::Prefill | Self::ExpertsPrefill => TensorCoreMode::Prefill,
            Self::QuantizedPrefill | Self::Fp8Prefill => TensorCoreMode::QuantizedPrefill,
            Self::Experts | Self::All => TensorCoreMode::All,
        }
    }

    fn projection_mode(self) -> TensorCoreMode {
        match self {
            Self::Off | Self::Experts | Self::ExpertsPrefill => TensorCoreMode::Off,
            Self::Prefill => TensorCoreMode::Prefill,
            Self::QuantizedPrefill => TensorCoreMode::QuantizedPrefill,
            Self::Fp8Prefill => TensorCoreMode::Fp8Prefill,
            Self::Projections | Self::All => TensorCoreMode::All,
        }
    }
}

/// North uses shared CubeCL attention and captures eligible decode sessions by default.
#[derive(Clone, Copy, Debug)]
pub struct NorthExecution {
    pub tensor_cores: NorthTensorCores,
    pub flash_prefill: bool,
    /// Enable CubeCL graph replay for inference.
    pub graphs: bool,
    pub reference_attention: bool,
}

impl Default for NorthExecution {
    fn default() -> Self {
        Self {
            tensor_cores: NorthTensorCores::Off,
            flash_prefill: true,
            graphs: true,
            reference_attention: false,
        }
    }
}

fn load_rms_norm(norm: &mut RmsNorm, data: TensorData, device: &Device) {
    norm.gamma = Param::from_tensor(Tensor::<1>::from_data(data, device));
}

#[derive(Clone, Debug)]
pub struct NorthConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub prefix_dense_intermediate_size: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub sliding_window: usize,
    pub sliding_pattern: Vec<bool>,
    pub leading_dense_layers: usize,
    pub rope_base: f64,
    pub norm_epsilon: f64,
    pub normalize_expert_weights: bool,
    pub expert_weights_scale: f64,
    pub logit_scale: f64,
    pub kv_cache_f16: bool,
    pub q8_activations: bool,
    pub execution: NorthExecution,
}

impl Default for NorthConfig {
    fn default() -> Self {
        Self {
            vocab_size: 262_144,
            hidden_size: 2048,
            num_layers: 49,
            num_heads: 32,
            num_kv_heads: 4,
            head_dim: 128,
            intermediate_size: 768,
            prefix_dense_intermediate_size: 3072,
            num_experts: 128,
            top_k: 8,
            sliding_window: 4096,
            sliding_pattern: (0..49).map(|i| i % 4 != 0).collect(),
            leading_dense_layers: 1,
            rope_base: 50_000.0,
            norm_epsilon: 1e-6,
            normalize_expert_weights: false,
            expert_weights_scale: 1.0,
            logit_scale: 1.0,
            kv_cache_f16: true,
            q8_activations: false,
            execution: NorthExecution::default(),
        }
    }
}

impl NorthConfig {
    pub fn from_gguf(loader: &GgufLoader) -> anyhow::Result<Self> {
        let meta = loader.model().metadata();
        anyhow::ensure!(
            meta.get("general.architecture").and_then(|v| v.as_str()) == Some("cohere2moe"),
            "expected cohere2moe GGUF"
        );
        let number = |key: &str| -> anyhow::Result<usize> {
            Ok(meta
                .get(key)
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow::anyhow!("missing metadata {key}"))? as usize)
        };
        let float =
            |key: &str, default: f64| meta.get(key).and_then(|v| v.as_f64()).unwrap_or(default);
        let mut cfg = Self::default();
        cfg.vocab_size = number("cohere2moe.vocab_size")?;
        cfg.hidden_size = number("cohere2moe.embedding_length")?;
        cfg.num_layers = number("cohere2moe.block_count")?;
        cfg.num_heads = number("cohere2moe.attention.head_count")?;
        cfg.num_kv_heads = number("cohere2moe.attention.head_count_kv")?;
        cfg.head_dim = number("cohere2moe.attention.key_length")?;
        cfg.intermediate_size = number("cohere2moe.expert_feed_forward_length")?;
        cfg.prefix_dense_intermediate_size = number("cohere2moe.feed_forward_length")?;
        cfg.num_experts = number("cohere2moe.expert_count")?;
        cfg.top_k = number("cohere2moe.expert_used_count")?;
        cfg.leading_dense_layers = number("cohere2moe.leading_dense_block_count")?;
        cfg.sliding_window = number("cohere2moe.attention.sliding_window")?;
        cfg.sliding_pattern = meta
            .get("cohere2moe.attention.sliding_window_pattern")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow::anyhow!("missing sliding-window pattern"))?
            .iter()
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| anyhow::anyhow!("invalid sliding-window flag"))
            })
            .collect::<anyhow::Result<_>>()?;
        cfg.rope_base = float("cohere2moe.rope.freq_base", 50_000.0);
        cfg.norm_epsilon = float("cohere2moe.attention.layer_norm_rms_epsilon", 1e-6);
        cfg.logit_scale = float("cohere2moe.logit_scale", 1.0);
        cfg.expert_weights_scale = float("cohere2moe.expert_weights_scale", 1.0);
        cfg.normalize_expert_weights = meta
            .get("cohere2moe.expert_weights_norm")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        anyhow::ensure!(
            number("cohere2moe.expert_gating_func")? == 2,
            "only North sigmoid gating is implemented"
        );
        anyhow::ensure!(
            cfg.num_layers > 0
                && cfg.leading_dense_layers <= cfg.num_layers
                && cfg.sliding_pattern.len() == cfg.num_layers
                && cfg.top_k > 0
                && cfg.top_k <= cfg.num_experts,
            "invalid North routing or attention metadata"
        );
        anyhow::ensure!(
            cfg.head_dim > 0
                && cfg.head_dim.is_multiple_of(2)
                && cfg.num_heads > 0
                && cfg.num_kv_heads > 0
                && cfg.num_heads.is_multiple_of(cfg.num_kv_heads),
            "invalid head dimensions"
        );
        Ok(cfg)
    }
}

/// KV state is separate from model weights and can be reset per generation.
#[derive(Clone)]
pub struct NorthCache {
    pub(crate) layers: Vec<Option<AttentionCache>>,
    pub position: usize,
}
impl NorthCache {
    pub fn new(layers: usize) -> Self {
        Self {
            layers: vec![None; layers],
            position: 0,
        }
    }

    /// Trim the cached suffix when all required attention keys are retained.
    pub fn rewind(&mut self, position: usize) -> bool {
        if position == 0 || position > self.position {
            return false;
        }
        if position == self.position {
            return true;
        }
        // Rewinding a trimmed sliding-window cache could need keys we already
        // evicted. Do not expose an incomplete cache to the next attention call.
        if self.layers.iter().any(|entry| {
            !entry.as_ref().is_some_and(|c| {
                c.start == 0 && c.end == self.position && c.graph_position.is_none()
            })
        }) {
            return false;
        }
        for entry in &mut self.layers {
            let c = entry.as_mut().unwrap();
            let [batch, heads, _, width] = c.k.dims();
            let range = [0..batch, 0..heads, 0..position, 0..width];
            c.k = c.k.clone().slice(range.clone());
            c.v = c.v.clone().slice(range);
            c.capacity = position;
            c.end = position;
            c.len = position;
        }
        self.position = position;
        true
    }
}

#[derive(Module, Debug)]
pub struct SwiGlu {
    gate: PackedLinear,
    up: PackedLinear,
    down: PackedLinear,
}

impl SwiGlu {
    pub fn new(hidden: usize, intermediate: usize, _device: &Device) -> Self {
        Self {
            gate: PackedLinear::new(hidden, intermediate),
            up: PackedLinear::new(hidden, intermediate),
            down: PackedLinear::new(intermediate, hidden),
        }
    }

    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let [gate, up] = PackedLinear::forward_shared([&self.gate, &self.up], x);
        self.down.forward(activation::silu(gate) * up)
    }
}

#[derive(Module, Debug)]
pub struct NorthMoe {
    router: PackedLinear,

    gate_exps: Option<PackedWeight>,
    up_exps: Option<PackedWeight>,
    down_exps: Option<PackedWeight>,
    // Separate gradient leaves during training, contiguous routed banks in a decoder.
    expert_lora: Vec<crate::model::training::Lora>,
    bank: Option<crate::model::training::Lora>,
    #[module(skip)]
    routes_seen: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
    #[module(skip)]
    updated: Vec<bool>,

    hidden_size: usize,
    intermediate_size: usize,
    top_k: usize,
    normalize_weights: bool,
    weights_scale: f64,
    #[module(skip)]
    tensor_cores: NorthTensorCores,
}

impl NorthMoe {
    pub fn new(cfg: &NorthConfig, _device: &Device) -> Self {
        Self {
            router: PackedLinear::new(cfg.hidden_size, cfg.num_experts),

            gate_exps: None,
            up_exps: None,
            down_exps: None,
            expert_lora: Vec::new(),
            bank: None,
            routes_seen: Default::default(),
            updated: Vec::new(),

            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            top_k: cfg.top_k,
            normalize_weights: cfg.normalize_expert_weights,
            weights_scale: cfg.expert_weights_scale,
            tensor_cores: cfg.execution.tensor_cores,
        }
    }

    pub fn load_experts(&mut self, gate: PackedWeight, up: PackedWeight, down: PackedWeight) {
        assert_eq!(
            (gate.desc.rows, gate.desc.columns),
            (self.intermediate_size, self.hidden_size)
        );
        assert_eq!(
            (up.desc.rows, up.desc.columns),
            (self.intermediate_size, self.hidden_size)
        );
        assert_eq!(
            (down.desc.rows, down.desc.columns),
            (self.hidden_size, self.intermediate_size)
        );
        let mode = self.tensor_cores.expert_mode();
        self.gate_exps = Some(gate.with_typed_kernels(mode));
        self.up_exps = Some(up.with_typed_kernels(mode));
        self.down_exps = Some(down.with_typed_kernels(mode));
    }

    fn load_experts_from_gguf(
        &mut self,
        loader: &GgufLoader,
        layer: usize,
        device: &Device,
        q8: bool,
    ) -> anyhow::Result<()> {
        let mode = self.tensor_cores.expert_mode();
        let requests = ["gate", "up", "down"]
            .map(|name| (format!("blk.{layer}.ffn_{name}_exps.weight"), mode));
        let [gate, up, down] = loader.tensor_gpu_batch(requests, device, q8)?;
        self.load_experts(gate, up, down);
        Ok(())
    }

    fn routes(&self, x: Tensor<3>) -> (Tensor<2>, Tensor<2, Int>) {
        let [batch, seq, _] = x.dims();
        let tokens = batch * seq;
        let autodiff = x.is_autodiff();
        let logits = self.router.forward(x);
        let experts = self.router.weight.as_ref().unwrap().desc.rows;
        let (mut weights, ids) = if (tokens >= 32
            || (tokens <= 8 && experts == 128 && self.top_k == 8))
            && !autodiff
            && experts <= 128
            && self.top_k <= 16
            && crate::target::Target::of(&logits.device()) == crate::target::Target::Cuda
        {
            kernels::sigmoid_topk(logits.reshape([tokens, experts]), self.top_k)
        } else {
            let probabilities = activation::sigmoid(logits).reshape([tokens, experts]);
            if autodiff {
                probabilities.topk_with_indices(self.top_k, 1)
            } else {
                kernels::topk(probabilities, self.top_k)
            }
        };
        if self.normalize_weights {
            weights = weights.clone() / weights.sum_dim(1).clamp_min(6.103515625e-5);
        }
        if self.weights_scale != 0.0 && self.weights_scale != 1.0 {
            weights = weights * self.weights_scale;
        }
        (weights, ids)
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward_impl(x, false)
    }

    fn forward_impl(&self, x: Tensor<3>, decode: bool) -> Tensor<3> {
        let [batch, seq, _] = x.dims();
        let tokens = batch * seq;
        let (weights, ids) = self.routes(x.clone());
        #[cfg(all(test, feature = "north-facet", feature = "cuda"))]
        schema::ROUTES.with(|r| {
            if let Some(routes) = r.borrow_mut().as_mut() {
                routes.push(ids.clone());
            }
        });
        let x = x.reshape([tokens, self.hidden_size]);
        if x.is_autodiff() || !self.expert_lora.is_empty() {
            return self.forward_tracked(x, weights, ids, batch, seq);
        }
        if let Some(bank) = &self.bank {
            let rows = tokens * self.top_k;
            let hidden = self
                .gate_exps
                .as_ref()
                .unwrap()
                .routed_swiglu(self.up_exps.as_ref().unwrap(), x, ids.clone())
                .reshape([rows, self.intermediate_size]);
            let reduced = bank
                .a
                .routed_matmul(hidden.clone(), ids.clone(), true)
                .reshape([rows, bank.a.desc.rows]);
            let delta = bank.b.routed_matmul(reduced, ids.clone(), true);
            let base = self
                .down_exps
                .as_ref()
                .unwrap()
                .routed_matmul(hidden, ids, true);
            return crate::kernel::combine_expert_outputs(base + delta, weights, decode).reshape([
                batch,
                seq,
                self.hidden_size,
            ]);
        }
        self.gate_exps
            .as_ref()
            .unwrap()
            .weighted_routed_mlp(
                self.up_exps.as_ref().unwrap(),
                self.down_exps.as_ref().unwrap(),
                x,
                ids,
                weights,
                decode,
            )
            .reshape([batch, seq, self.hidden_size])
    }

    // The fused routed kernels do not expose input adjoints. During training,
    // evaluate just the selected experts with ordinary differentiable matmuls.
    fn forward_tracked(
        &self,
        x: Tensor<2>,
        weights: Tensor<2>,
        ids: Tensor<2, Int>,
        batch: usize,
        seq: usize,
    ) -> Tensor<3> {
        let selected = ids
            .cast(burn::tensor::IntDType::I32)
            .to_data()
            .try_to_vec::<i32>()
            .expect("routed expert IDs");
        let gate = self.gate_exps.as_ref().unwrap();
        let up = self.up_exps.as_ref().unwrap();
        let down = self.down_exps.as_ref().unwrap();
        let routes = batch * seq * self.top_k;
        let mut by_expert = vec![Vec::<usize>::new(); gate.desc.experts];
        for (route, &expert) in selected.iter().enumerate() {
            let expert = expert as usize;
            assert!(expert < gate.desc.experts, "selected expert out of range");
            by_expert[expert].push(route);
        }
        let device = x.device();
        if !self.expert_lora.is_empty() {
            *self.routes_seen.lock().unwrap() = by_expert.iter().map(Vec::len).collect();
        }
        let flat_weights = weights.reshape([routes, 1]);
        let mut grouped = Vec::new();
        let mut inverse = vec![0i32; routes];
        let mut position = 0;
        for (expert, route_ids) in by_expert.iter().enumerate() {
            if route_ids.is_empty() {
                continue;
            }
            let token_ids = route_ids
                .iter()
                .map(|route| (route / self.top_k) as i32)
                .collect::<Vec<_>>();
            let token_ids =
                Tensor::<1, Int>::from_data(TensorData::new(token_ids, [route_ids.len()]), &device);
            let route_index = Tensor::<1, Int>::from_data(
                TensorData::new(
                    route_ids
                        .iter()
                        .map(|route| *route as i32)
                        .collect::<Vec<_>>(),
                    [route_ids.len()],
                ),
                &device,
            );
            let input = x.clone().select(0, token_ids);
            let hidden =
                activation::silu(gate.matmul(input.clone(), expert)) * up.matmul(input, expert);
            let mut output = down.matmul(hidden.clone(), expert);
            if let Some(lora) = self.expert_lora.get(expert) {
                output = output + lora.b.matmul(lora.a.matmul(hidden, 0), 0);
            }
            let output = output * flat_weights.clone().select(0, route_index);
            for &route in route_ids {
                inverse[route] = position as i32;
                position += 1;
            }
            grouped.push(output);
        }
        let inverse = Tensor::<1, Int>::from_data(TensorData::new(inverse, [routes]), &device);
        Tensor::cat(grouped, 0)
            .select(0, inverse)
            .reshape([batch * seq, self.top_k, self.hidden_size])
            .sum_dim(1)
            .reshape([batch, seq, self.hidden_size])
    }
}

#[derive(Module, Debug)]
pub struct NorthBlock {
    input_norm: RmsNorm,
    attn: NorthAttention,
    dense: Option<SwiGlu>,
    moe: Option<NorthMoe>,
}

impl NorthBlock {
    pub fn new(cfg: &NorthConfig, layer: usize, device: &Device) -> Self {
        let is_first_dense = layer < cfg.leading_dense_layers;

        Self {
            input_norm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.norm_epsilon)
                .init(device),
            attn: NorthAttention::new(cfg, layer, device),
            dense: is_first_dense
                .then(|| SwiGlu::new(cfg.hidden_size, cfg.prefix_dense_intermediate_size, device)),
            moe: (!is_first_dense).then(|| NorthMoe::new(cfg, device)),
        }
    }

    pub fn forward(&self, x: Tensor<3>, device: &Device) -> Tensor<3> {
        self.forward_cached(x, device, 0, &mut None, &mut RotaryCache::default())
    }
    fn forward_cached(
        &self,
        x: Tensor<3>,
        device: &Device,
        position: usize,
        past: &mut Option<AttentionCache>,
        rotary: &mut RotaryCache,
    ) -> Tensor<3> {
        let (x_norm, attn_out) = self.attention_branch(x.clone(), device, position, past, rotary);
        let mlp_out = match (&self.dense, &self.moe) {
            (Some(dense), None) => dense.forward(x_norm),
            (None, Some(moe)) => moe.forward_impl(
                x_norm,
                past.as_ref()
                    .is_some_and(|cache| cache.graph_position.is_some() && !cache.graph_prefill),
            ),
            _ => unreachable!(),
        };
        x + mlp_out + attn_out
    }

    fn attention_branch(
        &self,
        x: Tensor<3>,
        device: &Device,
        position: usize,
        past: &mut Option<AttentionCache>,
        rotary: &mut RotaryCache,
    ) -> (Tensor<3>, Tensor<3>) {
        let norm = prefill::input_norm(x, &self.input_norm);
        let attention =
            self.attn
                .forward_cached_with_rotary(norm.clone(), device, position, past, rotary);
        (norm, attention)
    }
}

#[derive(Module, Debug)]
pub struct NorthMiniCode {
    tok_embeddings: PackedEmbedding,
    layers: Vec<NorthBlock>,
    final_norm: RmsNorm,
    lm_head: PackedLinear,
    logit_scale: f64,
    q8_activations: bool,
    #[module(skip)]
    execution: NorthExecution,
    context: usize,
    vocab: usize,
}

impl super::Model for NorthMiniCode {
    fn model_info(&self) -> super::ModelInfo {
        super::ModelInfo {
            architecture: <Self as super::decoder::DecoderModel>::ARCHITECTURE,
            context: self.context,
            vocab: self.vocab,
        }
    }
}

impl super::decoder::DecoderModel for NorthMiniCode {
    const ARCHITECTURE: &'static str = "cohere2moe";
    type Cache = NorthCache;

    fn load_decoder(
        loader: &GgufLoader,
        options: super::decoder::LoadOptions,
        device: &Device,
    ) -> anyhow::Result<Self> {
        Self::load_with_tensor_cores(loader, options, device, NorthTensorCores::QuantizedPrefill)
    }

    fn new_cache(&self) -> Self::Cache {
        NorthMiniCode::new_cache(self)
    }

    fn cache_position(cache: &Self::Cache) -> usize {
        cache.position
    }

    fn append(&self, ids: Tensor<2, Int>, cache: &mut Self::Cache) -> anyhow::Result<Tensor<3>> {
        super::decoder::validate_chunk(&ids, cache.position, self.context)?;
        let device = ids.device();
        Ok(self.forward_cached(ids, &device, cache))
    }

    fn append_without_logits(
        &self,
        ids: Tensor<2, Int>,
        cache: &mut Self::Cache,
    ) -> anyhow::Result<()> {
        super::decoder::validate_chunk(&ids, cache.position, self.context)?;
        let device = ids.device();
        // KV tensors keep their required computation alive. Skip the final
        // RMSNorm and language-model head when intermediate logits are unused.
        drop(self.prefill_hidden(ids, &device, cache));
        Ok(())
    }

    fn prefill_chunk_size(&self, prompt_tokens: usize) -> usize {
        NorthMiniCode::prefill_chunk_size(self, prompt_tokens)
    }

    fn supports_continuation(&self, _device: &Device) -> bool {
        true
    }

    fn rewind_cache(&self, cache: &mut Self::Cache, position: usize) -> bool {
        cache.rewind(position)
    }

    fn decoder_session(
        &self,
        device: Device,
        end_position: usize,
    ) -> Box<dyn super::decoder::TextSession + '_> {
        if self.uses_graphs(&device) {
            Box::new(
                decode::NorthDecodeSession::new(self, self.new_cache(), &device)
                    .with_context_hint(end_position),
            )
        } else {
            super::decoder::cached_session(self, device)
        }
    }
}

impl NorthMiniCode {
    pub(crate) fn load_with_tensor_cores(
        loader: &GgufLoader,
        options: super::decoder::LoadOptions,
        device: &Device,
        tensor_cores: NorthTensorCores,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !options.q8_activations
                || crate::kernel::capabilities::client(device)
                    .is_some_and(|c| crate::kernel::capabilities::workgroup(&c, 128, 0)),
            "North Q8 activation rounding requires 128-thread CubeCL workgroups"
        );
        anyhow::ensure!(
            !options.q8_activations || tensor_cores != NorthTensorCores::Fp8Prefill,
            "FP8 prefill requires F32 activations for the fallback and decode paths"
        );
        let mut cfg = NorthConfig::from_gguf(loader)?;
        cfg.q8_activations = options.q8_activations;
        cfg.kv_cache_f16 = options.kv_f16;
        cfg.execution.tensor_cores = tensor_cores;
        let mut model = Self::try_new(cfg, device)?;
        model.load_gguf(loader, device)?;
        Ok(model)
    }

    pub(super) fn uses_graphs(&self, device: &Device) -> bool {
        self.execution.graphs
            && !device.is_autodiff()
            && self.layers.iter().all(|layer| {
                let attn = &layer.attn;
                !attn.reference
                    && [&attn.q_lora, &attn.v_lora]
                        .into_iter()
                        .flatten()
                        .all(|l| !l.a.is_trainable() && !l.b.is_trainable())
            })
    }

    fn ensure_cubecl(device: &Device) -> anyhow::Result<()> {
        anyhow::ensure!(
            crate::kernel::capabilities::client(device).is_some(),
            "North Mini Code requires a supported CubeCL device"
        );
        Ok(())
    }

    /// Initialize North on a supported CubeCL device.
    ///
    /// Panics if the device is unsupported.
    pub fn new(cfg: NorthConfig, device: &Device) -> Self {
        Self::try_new(cfg, device).expect("initialize North Mini Code")
    }

    fn try_new(cfg: NorthConfig, device: &Device) -> anyhow::Result<Self> {
        Self::ensure_cubecl(device)?;
        Ok(Self {
            tok_embeddings: PackedEmbedding::new(cfg.vocab_size, cfg.hidden_size),
            layers: (0..cfg.num_layers)
                .map(|i| NorthBlock::new(&cfg, i, device))
                .collect(),
            final_norm: RmsNormConfig::new(cfg.hidden_size)
                .with_epsilon(cfg.norm_epsilon)
                .init(device),
            lm_head: PackedLinear::new(cfg.hidden_size, cfg.vocab_size),
            logit_scale: cfg.logit_scale,
            q8_activations: cfg.q8_activations,
            execution: cfg.execution,
            context: 8192,
            vocab: cfg.vocab_size,
        })
    }

    pub(crate) fn prefill_chunk_size(&self, prompt_tokens: usize) -> usize {
        const DEFAULT: usize = 32;
        let Some(first) = self.layers.first() else {
            return DEFAULT;
        };
        // Only attention that materializes scores needs a context-dependent
        // cap. Tiled attention can use the routed kernel's workspace limit.
        let device = self.final_norm.gamma.val().device();
        let attention_limit = if self
            .layers
            .iter()
            .all(|layer| layer.attn.uses_tiled_prefill(&device))
        {
            prompt_tokens
        } else {
            let per_query = prompt_tokens.saturating_mul(first.attn.num_heads).max(1);
            (8 * 1024 * 1024) / per_query
        };
        self.layers
            .iter()
            .filter_map(|layer| layer.moe.as_ref())
            .map(|moe| {
                let limit = |weight: &Option<PackedWeight>| {
                    weight
                        .as_ref()
                        .and_then(|w| w.routed_prefill_limit(moe.top_k))
                        .unwrap_or(DEFAULT)
                };
                limit(&moe.gate_exps).min(limit(&moe.up_exps))
            })
            .min()
            .unwrap_or(DEFAULT)
            .min(attention_limit)
            .max(DEFAULT)
    }

    pub(crate) fn prefill_hidden(
        &self,
        input_ids: Tensor<2, Int>,
        device: &Device,
        cache: &mut NorthCache,
    ) -> Tensor<3> {
        self.prefill_with_taps(input_ids, device, cache, |_, _| {})
    }

    fn prefill_with_taps(
        &self,
        input_ids: Tensor<2, Int>,
        device: &Device,
        cache: &mut NorthCache,
        mut observe: impl FnMut(usize, &Tensor<3>),
    ) -> Tensor<3> {
        self.try_prefill_with_taps(input_ids, device, cache, |index, x| {
            observe(index, x);
            Ok::<_, std::convert::Infallible>(())
        })
        .unwrap()
    }

    fn try_prefill_with_taps<E>(
        &self,
        input_ids: Tensor<2, Int>,
        device: &Device,
        cache: &mut NorthCache,
        mut observe: impl FnMut(usize, &Tensor<3>) -> Result<(), E>,
    ) -> Result<Tensor<3>, E> {
        assert_eq!(cache.layers.len(), self.layers.len());
        let seq = input_ids.dims()[1];
        let mut x = self.tok_embeddings.forward(input_ids.without_autodiff());
        let mut rotary = RotaryCache::default();
        for (index, (layer, past)) in self.layers.iter().zip(&mut cache.layers).enumerate() {
            x = layer.forward_cached(x, device, cache.position, past, &mut rotary);
            observe(index, &x)?;
        }
        cache.position += seq;
        Ok(x)
    }
    pub fn forward(&self, input_ids: Tensor<2, Int>, device: &Device) -> Tensor<3> {
        self.logits(self.prefill_hidden(input_ids, device, &mut self.new_cache()))
    }
    /// Logits at the last real token of each right-padded input. Selecting
    /// hidden rows before the vocabulary projection also works with LoRA autodiff.
    pub fn forward_at_lengths(
        &self,
        ids: Tensor<2, Int>,
        lengths: &[usize],
    ) -> anyhow::Result<Tensor<2>> {
        let [batch, seq] = ids.dims();
        anyhow::ensure!(
            batch > 0
                && seq <= self.context
                && lengths.len() == batch
                && lengths.iter().all(|&n| n > 0 && n <= seq),
            "invalid batch lengths"
        );
        anyhow::ensure!(
            batch.saturating_mul(seq) <= i32::MAX as usize,
            "batch index overflow"
        );
        let device = ids.device().without_autodiff();
        let x = self.prefill_hidden(ids, &device, &mut self.new_cache());
        let hidden = x.dims()[2];
        let rows = lengths
            .iter()
            .enumerate()
            .map(|(i, &n)| (i * seq + n - 1) as i32)
            .collect::<Vec<_>>();
        let index = Tensor::<1, Int>::from_data(TensorData::new(rows, [batch]), &x.device());
        let selected = x
            .reshape([batch * seq, hidden])
            .select(0, index)
            .reshape([batch, 1, hidden]);
        let logits = self.logits(selected);
        let vocab = logits.dims()[2];
        Ok(logits.reshape([batch, vocab]))
    }

    pub fn new_cache(&self) -> NorthCache {
        NorthCache::new(self.layers.len())
    }
    /// Prefill or append tokens, returning logits for the last appended token.
    pub fn forward_cached(
        &self,
        input_ids: Tensor<2, Int>,
        device: &Device,
        cache: &mut NorthCache,
    ) -> Tensor<3> {
        let x = self.prefill_hidden(input_ids, device, cache);
        self.last_logits(x)
    }

    fn last_logits(&self, x: Tensor<3>) -> Tensor<3> {
        let [batch, seq, hidden] = x.dims();
        self.logits(x.slice([0..batch, seq - 1..seq, 0..hidden]))
    }

    // Use the same normalization for one decoded row and every verifier row.
    fn logits(&self, x: Tensor<3>) -> Tensor<3> {
        self.lm_head
            .forward(prefill::input_norm(x, &self.final_norm))
            * self.logit_scale
    }

    pub(crate) fn prepare_graph_cache(
        &self,
        cache: &mut NorthCache,
        positions: Tensor<1, Int>,
        bound: usize,
        detach: bool,
    ) {
        for (layer, past) in self.layers.iter().zip(&mut cache.layers) {
            layer
                .attn
                .prepare_graph_cache(past, positions.clone(), cache.position, bound, detach);
        }
    }
    pub fn load_gguf(&mut self, loader: &GgufLoader, device: &Device) -> anyhow::Result<()> {
        self.load_weights(loader, device, true, true)
    }

    fn load_weights(
        &mut self,
        loader: &GgufLoader,
        device: &Device,
        resident_experts: bool,
        load_io: bool,
    ) -> anyhow::Result<()> {
        Self::ensure_cubecl(device)?;
        let q8_activations = self.q8_activations;
        let mode = self.execution.tensor_cores.projection_mode();
        if load_io {
            let token_embd =
                loader.tensor_gpu_typed("token_embd.weight", device, mode, q8_activations)?;
            // Shared GPU storage for the tied embedding/output matrix.
            self.tok_embeddings.load(token_embd.clone());
            // The vocabulary projection already exposes enough output blocks.
            self.lm_head
                .load(token_embd.with_typed_kernels(TensorCoreMode::Off));

            load_rms_norm(
                &mut self.final_norm,
                loader.tensor("output_norm.weight")?,
                device,
            );
        }
        for (i, block) in self.layers.iter_mut().enumerate() {
            load_rms_norm(
                &mut block.input_norm,
                loader.tensor(&format!("blk.{i}.attn_norm.weight"))?,
                device,
            );

            let weight = |name| (format!("blk.{i}.{name}.weight"), mode);
            let [q, k, v, o] = ["attn_q", "attn_k", "attn_v", "attn_output"].map(weight);
            let [query, key, value, output] = if let Some(dense) = block.dense.as_mut() {
                let [gate, up, down] = ["ffn_gate", "ffn_up", "ffn_down"].map(weight);
                let [query, key, value, output, gate, up, down] = loader.tensor_gpu_batch(
                    [q, k, v, o, gate, up, down],
                    device,
                    q8_activations,
                )?;
                dense.gate.load(gate);
                dense.up.load(up);
                dense.down.load(down);
                [query, key, value, output]
            } else {
                let moe = block.moe.as_mut().expect("nonzero layers should be MoE");
                let router = weight("ffn_gate_inp");
                if resident_experts {
                    let expert_mode = self.execution.tensor_cores.expert_mode();
                    let [gate, up, down] = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
                        .map(|name| (format!("blk.{i}.{name}.weight"), expert_mode));
                    let [query, key, value, output, router, gate, up, down] = loader
                        .tensor_gpu_batch(
                            [q, k, v, o, router, gate, up, down],
                            device,
                            q8_activations,
                        )?;
                    moe.router.load(router);
                    moe.load_experts(gate, up, down);
                    [query, key, value, output]
                } else {
                    let [query, key, value, output, router] =
                        loader.tensor_gpu_batch([q, k, v, o, router], device, q8_activations)?;
                    moe.router.load(router);
                    [query, key, value, output]
                }
            };
            block.attn.q_proj.load(query);
            block.attn.k_proj.load(key);
            block.attn.v_proj.load(value);
            block.attn.o_proj.load(output);
            // Avoid queueing a second model-sized copy of uploads on unified memory.
            #[cfg(feature = "metal")]
            if matches!(
                crate::target::Target::of(device),
                crate::target::Target::Metal | crate::target::Target::NativeMetal
            ) {
                device.sync()?;
            }
        }

        self.context = loader
            .model()
            .metadata()
            .get("cohere2moe.context_length")
            .and_then(|v| v.as_u64())
            .unwrap_or(8192) as usize;
        Ok(())
    }
}

#[cfg(all(
    test,
    any(feature = "cuda", all(feature = "metal", target_os = "macos"))
))]
mod tests {
    use super::*;
    use crate::loader::tests::{f32_bytes, fixture, new_quant_fixture};
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn north_packed_embedding_head_on_cuda() {
        north_packed_embedding_head_on(burn::backend::CudaDevice::default().into());
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal"]
    fn north_packed_embedding_head_on_native_metal() {
        north_packed_embedding_head_on(Device::metal());
    }

    fn north_packed_embedding_head_on(device: Device) {
        let raw = new_quant_fixture(16, 66);
        let f = fixture(vec![
            ("token_embd.weight", vec![256, 512], 16, raw.clone()),
            (
                "output_norm.weight",
                vec![256],
                0,
                f32_bytes(&vec![1.0; 256]),
            ),
        ]);
        let cfg = NorthConfig {
            vocab_size: 512,
            hidden_size: 256,
            num_layers: 0,
            ..NorthConfig::default()
        };
        let mut model = NorthMiniCode::new(cfg, &device);
        assert!(model.tok_embeddings.weight.is_none());
        assert!(model.lm_head.weight.is_none());
        model.load_gguf(&f.loader, &device).unwrap();
        assert_eq!(
            model
                .tok_embeddings
                .weight
                .as_ref()
                .unwrap()
                .resident_bytes(),
            raw.len()
        );
        assert_eq!(
            model.lm_head.weight.as_ref().unwrap().resident_bytes(),
            raw.len()
        );
        let logits = model.forward(Tensor::<2, Int>::from_ints([[2, 3]], &device), &device);
        assert_eq!(logits.dims(), [1, 2, 512]);
        assert!(
            logits
                .to_data()
                .try_to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and NORTH_GGUF; loads the packed model into VRAM"]
    fn north_all_weights_resident_packed_cuda() {
        let device: Device = burn::backend::CudaDevice::default().into();
        let loader = GgufLoader::open(&std::env::var("NORTH_GGUF").unwrap()).unwrap();
        let mut model = NorthMiniCode::new(NorthConfig::default(), &device);
        model.load_gguf(&loader, &device).unwrap();
        let mut bytes = model
            .tok_embeddings
            .weight
            .as_ref()
            .unwrap()
            .resident_bytes();
        let mut matrices = 1;
        for layer in &model.layers {
            for linear in [
                &layer.attn.q_proj,
                &layer.attn.k_proj,
                &layer.attn.v_proj,
                &layer.attn.o_proj,
            ] {
                bytes += linear.weight.as_ref().unwrap().resident_bytes();
                matrices += 1;
            }
            if let Some(dense) = &layer.dense {
                for linear in [&dense.gate, &dense.up, &dense.down] {
                    bytes += linear.weight.as_ref().unwrap().resident_bytes();
                    matrices += 1;
                }
            }
            if let Some(moe) = &layer.moe {
                bytes += moe.router.weight.as_ref().unwrap().resident_bytes();
                matrices += 1;
                for weight in [&moe.gate_exps, &moe.up_exps, &moe.down_exps] {
                    bytes += weight.as_ref().unwrap().resident_bytes();
                    matrices += 1;
                }
            }
        }
        let expected: usize = loader
            .model()
            .tensors()
            .iter()
            .filter(|t| t.shape.len() >= 2)
            .map(|t| loader.tensor_bytes(t).unwrap().len())
            .sum();
        assert_eq!(bytes, expected);
        assert_eq!(
            matrices,
            loader
                .model()
                .tensors()
                .iter()
                .filter(|t| t.shape.len() >= 2)
                .count()
        );
        println!(
            "PACKED RESIDENT: {matrices} matrices, {bytes} bytes ({:.3} GiB); tied embedding/head share storage",
            bytes as f64 / (1u64 << 30) as f64
        );
        device.sync().unwrap();
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA"]
    fn north_topk_routing_cuda() {
        let device = Device::cuda(0);
        let (moe, input) = north_topk_routing(device.clone());
        let tracked_device = device.autodiff();
        let tracked = Tensor::<2>::from_floats(input, &tracked_device)
            .reshape([1, 2, 3])
            .require_grad();
        let loss = moe.forward(tracked.clone()).sum();
        let analytic = tracked
            .grad(&loss.backward())
            .expect("routed MoE input gradient")
            .to_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let mut values = Vec::new();
        for delta in [-0.001f32, 0.001] {
            let mut shifted = input;
            shifted[0][0] += delta;
            let x = Tensor::<2>::from_floats(shifted, &tracked_device)
                .reshape([1, 2, 3])
                .require_grad();
            values.push(moe.forward(x).sum().into_scalar::<f32>());
        }
        let numerical = (values[1] - values[0]) / 0.002;
        assert!(
            (analytic - numerical).abs() < 0.01 * analytic.abs() + 1e-4,
            "routed input gradient: analytic={analytic}, numerical={numerical}"
        );
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires native Metal"]
    fn north_topk_routing_native_metal() {
        north_topk_routing(Device::metal());
    }

    fn north_topk_routing(device: Device) -> (NorthMoe, [[f32; 3]; 2]) {
        let cfg = NorthConfig {
            hidden_size: 3,
            intermediate_size: 2,
            num_experts: 4,
            top_k: 2,
            ..NorthConfig::default()
        };
        let mut moe = NorthMoe::new(&cfg, &device);
        let router = vec![
            1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -1.0, -1.0, -1.0,
        ];
        let gate: Vec<f32> = (0..24).map(|i| (i as f32 % 7.0 - 3.0) * 0.125).collect();
        let up: Vec<f32> = (0..24).map(|i| (i as f32 % 5.0 - 1.0) * 0.25).collect();
        let down: Vec<f32> = (0..24).map(|i| (i as f32 % 11.0 - 4.0) * 0.125).collect();
        let pack =
            |v: &[f32], shape| PackedWeight::from_gguf(&f32_bytes(v), shape, 0, &device).unwrap();
        moe.router.load(pack(&router, Shape::new([4, 3])));
        moe.load_experts(
            pack(&gate, Shape::new([4, 2, 3])),
            pack(&up, Shape::new([4, 2, 3])),
            pack(&down, Shape::new([4, 3, 2])),
        );
        let input = [[1.0f32, 2.0, 3.0], [2.0, -1.0, 0.5]];
        let actual = moe
            .forward(Tensor::<2>::from_floats(input, &device).reshape([1, 2, 3]))
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let mut expected = Vec::new();
        for x in input {
            let probs: Vec<f32> = router
                .chunks_exact(3)
                .map(|row| {
                    1.0 / (1.0 + (-row.iter().zip(x).map(|(&w, v)| w * v).sum::<f32>()).exp())
                })
                .collect();
            let mut ids: Vec<usize> = (0..4).collect();
            ids.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
            let mut out = [0.0; 3];
            for &e in &ids[..2] {
                let mut intermediate = [0.0; 2];
                for j in 0..2 {
                    let g: f32 = (0..3).map(|k| gate[e * 6 + j * 3 + k] * x[k]).sum();
                    let u: f32 = (0..3).map(|k| up[e * 6 + j * 3 + k] * x[k]).sum();
                    intermediate[j] = g / (1.0 + (-g).exp()) * u;
                }
                for j in 0..3 {
                    out[j] += (0..2)
                        .map(|k| down[e * 6 + j * 2 + k] * intermediate[k])
                        .sum::<f32>()
                        * probs[e];
                }
            }
            expected.extend(out);
        }
        for (a, b) in actual.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-5 * (1.0 + b.abs()), "{a} != {b}");
        }
        (moe, input)
    }
}
