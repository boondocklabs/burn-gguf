//! Qwen4-35B-A3B text decoder. Dense projections and fused expert stacks
//! stay packed on device. Only the n-gram lookup table stays on the host.
use super::{FlashNext, FlashNextCache, Ple, Weights, decode};
use crate::packed::TensorCoreMode;
use crate::{DecoderModel, GgufLoader, LoadOptions, Model, ModelInfo, PackedWeight};
use anyhow::{Result, ensure};
use burn::tensor::{DType, Device, Int, IntDType, Tensor, TensorData, activation};

mod graph;
pub(super) mod mixer;
pub use graph::Qwen4Session;

const VOCAB: usize = 248320;
const WIDTH: usize = 2048;
const LAYERS: usize = 40;
const TOP_K: usize = 8;
const CONTEXT: usize = 1048576;

struct Experts {
    gate_up: PackedWeight,
    down: PackedWeight,
}

impl Experts {
    fn apply(&self, x: Tensor<2>, logits: Tensor<2>) -> Tensor<2> {
        let tokens = x.dims()[0];
        let rows = tokens * TOP_K;
        let (scores, ids) = crate::kernel::attention::topk(logits, TOP_K);
        let weights = activation::softmax(scores, 1);
        let gu = self
            .gate_up
            .routed_matmul(x, ids.clone(), false)
            .reshape([rows, 1024]);
        let hidden =
            activation::silu(gu.clone().slice([0..rows, 0..512])) * gu.slice([0..rows, 512..1024]);
        let out = self.down.routed_matmul(hidden, ids, true);
        crate::kernel::combine_expert_outputs(out, weights, tokens == 1).reshape([tokens, WIDTH])
    }
}

impl Ple {
    // Apply the four-tap, dilation-three convolution to an entire prompt
    // chunk. Keep the last nine normalized rows in the decode cache layout.
    fn qwen4_batch(
        &self,
        embedding: &[u8],
        h: Tensor<3>,
        hist: &mut std::collections::VecDeque<Tensor<2>>,
    ) -> Tensor<3> {
        let seq = h.dims()[0];
        let d = h.device();
        let e = Tensor::<2>::from_data(TensorData::new(decode(embedding), [seq, WIDTH]), &d);
        let norm = |x: Tensor<3>, gamma: &Tensor<2>| {
            let scale = (x.clone().square().mean_dim(2) + 1e-6).sqrt().recip();
            x * scale * gamma.clone().unsqueeze_dim::<3>(0)
        };
        let key = norm(
            self.key.apply(e.clone()).reshape([seq, 4, WIDTH]),
            &self.gamma_key,
        );
        let query = norm(h.clone(), &self.gamma_query);
        let dot = (query * key).sum_dim(2) / (WIDTH as f32).sqrt();
        let gate = activation::sigmoid(dot.clone().sign() * dot.abs().clamp_min(1e-6).sqrt());
        let gated = self.value.apply(e).reshape([seq, 1, WIDTH]) * gate;
        let normalized = norm(gated.clone(), &self.gamma_conv).reshape([seq, 4 * WIDTH]);
        let mut history = Vec::new();
        if hist.len() < 9 {
            history.push(Tensor::zeros([9 - hist.len(), 4 * WIDTH], &d));
        }
        history.extend(hist.drain(..).map(|t| t.reshape([1, 4 * WIDTH])));
        history.push(normalized);
        let all = Tensor::cat(history, 0);
        let mut conv = Tensor::zeros([seq, 4 * WIDTH], &d);
        for k in 0..4 {
            let tap = self
                .kernel
                .clone()
                .slice([0..4 * WIDTH, k..k + 1])
                .reshape([1, 4 * WIDTH]);
            conv = conv + all.clone().slice([3 * k..3 * k + seq, 0..4 * WIDTH]) * tap;
        }
        for i in seq..seq + 9 {
            hist.push_back(
                all.clone()
                    .slice([i..i + 1, 0..4 * WIDTH])
                    .reshape([4 * WIDTH, 1]),
            );
        }
        h + gated + activation::silu(conv).reshape([seq, 4, WIDTH])
    }
}

pub struct Qwen4 {
    core: FlashNext,
    embedding: PackedWeight,
    experts: Vec<Experts>,
}

impl Model for Qwen4 {
    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            architecture: Self::ARCHITECTURE,
            context: CONTEXT,
            vocab: VOCAB,
        }
    }
}

impl DecoderModel for Qwen4 {
    const ARCHITECTURE: &'static str = "qwen4";
    type Cache = FlashNextCache;

    fn load_decoder(loader: &GgufLoader, options: LoadOptions, device: &Device) -> Result<Self> {
        Self::load_with_prefill(loader, options, device, true)
    }

    fn decoder_session(&self, device: Device, _: usize) -> Box<dyn crate::TextSession + '_> {
        if graph::supported(&device) {
            Box::new(self.session(self.new_cache()))
        } else {
            crate::model::decoder::cached_session(self, device)
        }
    }

    fn new_cache(&self) -> Self::Cache {
        self.core.new_cache()
    }
    fn cache_position(cache: &Self::Cache) -> usize {
        cache.ids.len()
    }
    fn prefill_chunk_size(&self, _: usize) -> usize {
        if graph::supported(&self.core.device) {
            512
        } else {
            128
        }
    }

    fn append(&self, ids: Tensor<2, Int>, cache: &mut Self::Cache) -> Result<Tensor<3>> {
        let last = self.forward_chunk(ids, cache)?;
        Ok(self.core.readout(last).reshape([1, 1, VOCAB]))
    }

    fn append_without_logits(&self, ids: Tensor<2, Int>, cache: &mut Self::Cache) -> Result<()> {
        self.forward_chunk(ids, cache).map(drop)
    }
}

impl Qwen4 {
    /// Use FP8 dense and INT8 expert prefill where supported, or select
    /// the previous FP16 path explicitly. Decode always uses the GGUF weights.
    pub fn load_with_prefill(
        loader: &GgufLoader,
        options: LoadOptions,
        device: &Device,
        fp8: bool,
    ) -> Result<Self> {
        ensure!(!options.q8_activations, "Qwen4 requires F32 activations");
        ensure!(
            crate::kernel::capabilities::row_plane(device).is_some()
                && crate::kernel::attention::supports_gqa(device, 256),
            "Qwen4 requires CubeCL with fixed planes and 256-thread GQA"
        );
        let mut w = Weights::from_gguf(loader)?;
        let expert_mode = if fp8 {
            w.dense_mode = TensorCoreMode::Fp8Prefill;
            TensorCoreMode::QuantizedPrefill
        } else {
            TensorCoreMode::Prefill
        };
        let c = &w.config["text_config"];
        for (key, n) in [
            ("num_hidden_layers", LAYERS),
            ("hc_count", 4),
            ("hc_lowrank", 256),
            ("linear_key_head_dim", 128),
            ("linear_value_head_dim", 128),
            ("linear_conv_kernel_dim", 4),
            ("indexer_budget", 2048),
            ("indexer_compress_ratio", 4),
            ("indexer_n_heads", 4),
            ("indexer_kv_heads", 1),
            ("indexer_head_dim", 128),
            ("ple_embed_dim", WIDTH),
            ("ple_conv_kernel_size", 4),
            ("ngram_size", 3),
            ("heads_per_ngram", 8),
            ("split_ngram_parts", 128),
            ("hidden_size", WIDTH),
            ("num_attention_heads", 16),
            ("num_key_value_heads", 2),
            ("head_dim", 256),
            ("linear_num_value_heads", 32),
            ("linear_num_key_heads", 16),
            ("num_experts", 256),
            ("num_experts_per_tok", TOP_K),
            ("moe_intermediate_size", 512),
            ("vocab_size", VOCAB),
            ("max_position_embeddings", CONTEXT),
        ] {
            ensure!(c[key].as_u64() == Some(n as u64), "unsupported Qwen4 {key}");
        }
        ensure!(
            c["rms_norm_eps"].as_f64() == Some(1e-6)
                && c["rope_parameters"]["partial_rotary_factor"].as_f64() == Some(0.25)
                && c["rope_parameters"]["rope_theta"].as_f64() == Some(1e7)
                && c["output_gate_type"] == "sigmoid",
            "unsupported Qwen4 normalization, rotary or gate settings"
        );
        let embedding = loader.tensor_gpu("model.language_model.embed_tokens.weight", device)?;
        ensure!(
            embedding.shape() == [1, VOCAB, WIDTH],
            "invalid Qwen4 embedding"
        );
        let kv_dtype = if options.kv_f16 {
            DType::F16
        } else {
            DType::F32
        };
        let core = FlashNext::from_weights(w, device, CONTEXT, None, true, kv_dtype)?;
        let mut experts = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let prefix = format!("model.language_model.layers.{layer}.mlp.experts");
            let gate_up = loader.tensor_gpu_typed(
                &format!("{prefix}.gate_up_proj"),
                device,
                expert_mode,
                false,
            )?;
            let down = loader.tensor_gpu_typed(
                &format!("{prefix}.down_proj"),
                device,
                expert_mode,
                false,
            )?;
            ensure!(
                gate_up.shape() == [256, 1024, WIDTH] && down.shape() == [256, WIDTH, 512],
                "invalid experts in layer {layer}"
            );
            experts.push(Experts { gate_up, down });
        }
        Ok(Self {
            core,
            embedding,
            experts,
        })
    }

    fn forward_chunk(&self, ids: Tensor<2, Int>, cache: &mut FlashNextCache) -> Result<Tensor<2>> {
        crate::model::decoder::validate_chunk(&ids, cache.ids.len(), CONTEXT)?;
        let tokens = ids
            .clone()
            .cast(IntDType::I32)
            .try_into_data()?
            .try_to_vec::<i32>()?;
        ensure!(
            tokens.iter().all(|&id| (id as usize) < VOCAB),
            "invalid Qwen4 token"
        );
        let embeddings = self.embedding.embedding(ids).reshape([tokens.len(), WIDTH]);
        let seq = tokens.len();
        let start = cache.ids.len();
        cache.ids.extend(tokens.into_iter().map(|i| i as u32));
        if seq == 1 {
            let mut h = embeddings.expand([4, WIDTH]);
            for (l, b) in self.core.blocks.iter().enumerate() {
                let (residual, x, inject) = self.core.before_experts(l, start, h, cache)?;
                let (logits, shared) = b.router_shared(x.clone());
                h = residual + (shared + self.experts[l].apply(x, logits)) * inject;
            }
            return Ok(h);
        }
        let mut h = embeddings.reshape([seq, 1, WIDTH]).expand([seq, 4, WIDTH]);
        let capacity = cache.kv_capacity(start + seq, CONTEXT);
        for (l, b) in self.core.blocks.iter().enumerate() {
            if l == self.core.ple_layer {
                let e = self.core.ple.ngrams(
                    &self.core.weights,
                    &cache.ids[..start],
                    &cache.ids[start..],
                )?;
                h = self.core.ple.qwen4_batch(&e, h, &mut cache.ple);
            }
            let (mixed, inject) = b.am.mix_batch(h.clone());
            let attn = b
                .attention
                .apply(mixed, &mut cache.states[l], start, capacity)?;
            h = h + attn.reshape([seq, 1, WIDTH]) * inject;
            let (x, inject) = b.fm.mix_batch(h.clone());
            let (logits, shared) = b.router_shared(x.clone());
            h = h + (shared + self.experts[l].apply(x, logits)).reshape([seq, 1, WIDTH]) * inject;
        }
        Ok(h.slice([seq - 1..seq, 0..4, 0..WIDTH]).reshape([4, WIDTH]))
    }
}
