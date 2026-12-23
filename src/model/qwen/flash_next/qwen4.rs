//! Qwen4-35B-A3B text decoder. Dense projections and fused expert stacks
//! stay packed on device. Only the n-gram lookup table stays on the host.
use super::{FlashNext, FlashNextCache, Weights};
use crate::{DecoderModel, GgufLoader, LoadOptions, Model, ModelInfo, PackedWeight};
use anyhow::{Result, ensure};
use burn::tensor::{Device, Int, IntDType, Tensor, activation};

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
        let (scores, ids) = logits.topk_with_indices(TOP_K, 1);
        let weights = activation::softmax(scores, 1);
        let gu = self
            .gate_up
            .routed_matmul(x, ids.clone(), false)
            .reshape([TOP_K, 1024]);
        let hidden = activation::silu(gu.clone().slice([0..TOP_K, 0..512]))
            * gu.slice([0..TOP_K, 512..1024]);
        let out = self.down.routed_matmul(hidden, ids, true);
        (out * weights.reshape([1, TOP_K, 1]))
            .sum_dim(1)
            .reshape([1, WIDTH])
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
        ensure!(!options.q8_activations, "Qwen4 requires F32 activations");
        ensure!(
            crate::kernel::capabilities::row_plane(device).is_some()
                && crate::kernel::attention::supports_gqa(device, 256),
            "Qwen4 requires CubeCL with fixed planes and 256-thread GQA"
        );
        let w = Weights::from_gguf(loader)?;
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
        let core = FlashNext::from_weights(w, device, CONTEXT, None, true)?;
        let mut experts = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let prefix = format!("model.language_model.layers.{layer}.mlp.experts");
            let gate_up = loader.tensor_gpu(&format!("{prefix}.gate_up_proj"), device)?;
            let down = loader.tensor_gpu(&format!("{prefix}.down_proj"), device)?;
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

    fn new_cache(&self) -> Self::Cache {
        self.core.new_cache()
    }
    fn cache_position(cache: &Self::Cache) -> usize {
        cache.ids.len()
    }
    fn append(&self, ids: Tensor<2, Int>, cache: &mut Self::Cache) -> Result<Tensor<3>> {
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
        let mut last = None;
        for (i, token) in tokens.into_iter().enumerate() {
            let mut h = embeddings
                .clone()
                .slice([i..i + 1, 0..WIDTH])
                .expand([4, WIDTH]);
            let pos = cache.ids.len();
            cache.ids.push(token as u32);
            for (l, b) in self.core.blocks.iter().enumerate() {
                let (residual, x, inject) = self.core.before_experts(l, pos, h, cache)?;
                let (logits, shared) = b.router_shared(x.clone());
                h = residual + (shared + self.experts[l].apply(x, logits)) * inject;
            }
            last = Some(h);
        }
        Ok(self.core.readout(last.unwrap()).reshape([1, 1, VOCAB]))
    }
}
