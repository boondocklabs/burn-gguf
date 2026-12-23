//! Qwen Flash-Next text decoder components for host-backed checkpoints.
mod decode_graph;
pub use decode_graph::RoutedDecode;
pub mod ngram;
mod qk;
mod qsa;
pub mod qwen4;
mod select_device;
pub mod weights;
use crate::packed::PackedWeight;
use anyhow::{Context, Result, ensure};
use burn::tensor::{DType, Device, Shape, Tensor, TensorData, Transaction, activation};
use gguf_rs::GGMLType;
use safetensors::Dtype;
use std::sync::Arc;
use weights::{Weights, decode};

struct Linear(PackedWeight);
impl Linear {
    fn load(w: &Weights, key: &str, device: &Device) -> Result<Self> {
        if let Some(loader) = &w.gguf {
            return Ok(Self(loader.tensor_gpu_typed(
                key,
                device,
                w.dense_mode,
                false,
            )?));
        }
        let [rows, cols] = *w.shape(key)? else {
            anyhow::bail!("invalid matrix {key}")
        };
        if w.bf16_projections {
            let raw = w.raw(key, Dtype::BF16)?;
            return Ok(Self(PackedWeight::from_gguf(
                raw,
                Shape::new([rows, cols]),
                GGMLType::BF16 as u32,
                device,
            )?));
        }
        let bytes = w.q4_0(key, cols)?;
        Ok(Self(PackedWeight::from_gguf_bytes(
            bytes.into(),
            Shape::new([rows, cols]),
            GGMLType::Q4_0 as u32,
            device,
        )?))
    }
    fn apply(&self, x: Tensor<2>) -> Tensor<2> {
        self.0.matmul(x, 0)
    }
}
fn row(values: Vec<f32>, device: &Device) -> Tensor<2> {
    let len = values.len();
    Tensor::from_data(TensorData::new(values, [1, len]), device)
}
fn rms(x: Tensor<2>, gamma: &Tensor<2>) -> Tensor<2> {
    x.clone() * (x.square().mean_dim(1) + 1e-6).sqrt().recip() * gamma.clone()
}

fn rms_decode(x: Tensor<2>, gamma: &Tensor<2>) -> Tensor<2> {
    static FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *FUSED.get_or_init(|| {
        std::env::var_os("BURN_GGUF_FLASH_FUSED_RMS").is_some_and(|value| value == "1")
    }) && crate::kernel::capabilities::row_plane(&x.device()).is_some()
    {
        return crate::model::turnsense_kernels::rms_norm_matrix(x, gamma.clone(), 1e-6);
    }
    rms(x, gamma)
}

fn rms_fused(x: Tensor<2>, gamma: &Tensor<2>) -> Tensor<2> {
    if crate::kernel::capabilities::row_plane(&x.device()).is_some() {
        // Use a fixed row reduction for DeltaNet prefill. The generic fused
        // reduction can produce different results on its first and later runs.
        return crate::model::turnsense_kernels::rms_norm_matrix(x, gamma.clone(), 1e-6);
    }
    rms(x, gamma)
}
struct Mixer {
    fused_rms: bool,
    gamma: Tensor<2>,
    down: Linear,
    up: Linear,
    inject: Option<Linear>,
}
impl Mixer {
    fn load(w: &Weights, prefix: &str, device: &Device, head: bool) -> Result<Self> {
        let key = |name: &str| format!("{prefix}.{name}.weight");
        Ok(Self {
            fused_rms: w.gguf.is_some(),
            gamma: row(w.values(&key("hc_norm"))?, device).reshape([4, w.hidden()]) + 1.0,
            down: Linear::load(w, &key("input_mix_weight_down"), device)?,
            up: Linear::load(w, &key("input_mix_weight_up"), device)?,
            inject: if head {
                None
            } else {
                Some(Linear::load(w, &key("block_inject_weight"), device)?)
            },
        })
    }
    fn mix(&self, h: Tensor<2>) -> (Tensor<2>, Option<Tensor<2>>) {
        let width = self.gamma.dims()[1];
        let xn = if self.fused_rms {
            rms_fused(h, &self.gamma)
        } else {
            rms_decode(h, &self.gamma)
        }
        .reshape([1, 4 * width]);
        let (down, inject) = if let Some(p) = &self.inject {
            let (down, raw) = self.down.0.decode_pair(&p.0, xn.clone());
            (down, Some(raw))
        } else {
            (self.down.apply(xn.clone()), None)
        };
        let gate = self.up.apply(activation::silu(down * 0.25));
        if width == 2048
            && self.fused_rms
            && crate::target::Target::of(&xn.device()) == crate::target::Target::Cuda
            && let Some(raw) = &inject
        {
            let (mixed, scales) = qwen4::mixer::combine(xn, gate, raw.clone());
            return (mixed, Some(scales));
        }
        let inject = inject.map(|raw| activation::sigmoid(raw * 0.25).reshape([4, 1]) * 2.);
        (
            (xn * activation::sigmoid(gate))
                .reshape([4, width])
                .mean_dim(0),
            inject,
        )
    }
    fn mix_batch(&self, hidden: Tensor<3>) -> (Tensor<2>, Tensor<3>) {
        let [seq, _, width] = hidden.dims();
        if width == 2048
            && self.fused_rms
            && crate::target::Target::of(&hidden.device()) == crate::target::Target::Cuda
        {
            let xn =
                rms_fused(hidden.reshape([seq * 4, width]), &self.gamma).reshape([seq, 4 * width]);
            let down = self.down.apply(xn.clone());
            let gate = self.up.apply(activation::silu(down * 0.25));
            let inject = self.inject.as_ref().unwrap().apply(xn.clone());
            let (mixed, scales) = qwen4::mixer::combine(xn, gate, inject);
            return (mixed, scales.reshape([seq, 4, 1]));
        }
        let gamma = self
            .gamma
            .clone()
            .unsqueeze_dim::<3>(0)
            .expand([seq, 4, width])
            .reshape([seq * 4, width]);
        let xn = rms(hidden.reshape([seq * 4, width]), &gamma).reshape([seq, 4 * width]);
        let gate = activation::sigmoid(
            self.up
                .apply(activation::silu(self.down.apply(xn.clone()) * 0.25)),
        );
        let inject = activation::sigmoid(self.inject.as_ref().unwrap().apply(xn.clone()) * 0.25)
            .reshape([seq, 4, 1])
            * 2.0;
        let mixed = (xn * gate)
            .reshape([seq, 4, width])
            .mean_dim(1)
            .reshape([seq, width]);
        (mixed, inject)
    }
}

struct Ple {
    key: Linear,
    value: Linear,
    gamma_key: Tensor<2>,
    gamma_query: Tensor<2>,
    gamma_conv: Tensor<2>,
    kernel: Tensor<2>,
    ngrams: Arc<Ngrams>,
}

enum Ngrams {
    Local(ngram::Index),
    Remote(std::sync::Mutex<ngram::Client>),
}

impl Ple {
    fn load(
        w: &Weights,
        prefix: &str,
        d: &Device,
        server: Option<std::net::SocketAddr>,
    ) -> Result<Self> {
        let norm = |name: &str| -> Result<Tensor<2>> {
            Ok(
                row(w.values(&format!("{prefix}.{name}.weight"))?, d).reshape([4, w.hidden()])
                    + 1.0,
            )
        };
        Ok(Self {
            key: Linear::load(w, &format!("{prefix}.key_proj.weight"), d)?,
            value: Linear::load(w, &format!("{prefix}.value_proj.weight"), d)?,
            gamma_key: norm("norm_key")?,
            gamma_query: norm("norm_query")?,
            gamma_conv: norm("norm_conv")?,
            kernel: row(w.values(&format!("{prefix}.conv1d.weight"))?, d)
                .reshape([4 * w.hidden(), 4]),
            ngrams: Arc::new(match server {
                Some(address) => Ngrams::Remote(std::sync::Mutex::new(ngram::Client::new(address))),
                None => Ngrams::Local(ngram::Index::load(w)?),
            }),
        })
    }

    fn ngrams(&self, w: &Weights, history: &[u32], tokens: &[u32]) -> Result<Vec<u8>> {
        self.ngrams.rows(w, history, tokens)
    }

    fn project(&self, embedding: &[u8], device: &Device) -> (Tensor<2>, Tensor<2>) {
        let e = row(decode(embedding), device);
        let key = self.key(e.clone());
        (key, self.value.apply(e))
    }

    fn key(&self, e: Tensor<2>) -> Tensor<2> {
        rms(
            self.key.apply(e).reshape(self.gamma_key.dims()),
            &self.gamma_key,
        )
    }

    fn apply(
        &self,
        embedding: &[u8],
        h: Tensor<2>,
        hist: &mut std::collections::VecDeque<Tensor<2>>,
    ) -> Tensor<2> {
        let e = row(decode(embedding), &h.device());
        let key = self.key(e.clone());
        self.apply_projected(key, || self.value.apply(e), h, hist)
    }

    fn apply_projected(
        &self,
        key: Tensor<2>,
        value: impl FnOnce() -> Tensor<2>,
        h: Tensor<2>,
        hist: &mut std::collections::VecDeque<Tensor<2>>,
    ) -> Tensor<2> {
        let width = h.dims()[1];
        let dot = (rms(h.clone(), &self.gamma_query) * key).sum_dim(1) / (width as f32).sqrt();
        let gated =
            value() * activation::sigmoid(dot.clone().sign() * dot.abs().clamp_min(1e-6).sqrt());
        let normalized = rms(gated.clone(), &self.gamma_conv).reshape([4 * width, 1]);
        hist.push_back(normalized);
        let mut conv = Tensor::zeros([4 * width, 1], &h.device());
        for k in 0..4 {
            if let Some(pos) = hist.len().checked_sub(1 + 3 * (3 - k)) {
                conv =
                    conv + hist[pos].clone() * self.kernel.clone().slice([0..4 * width, k..k + 1]);
            }
        }
        if hist.len() > 9 {
            hist.pop_front();
        }
        h + gated + activation::silu(conv).reshape([4, width])
    }
}

impl Ngrams {
    fn rows(&self, weights: &Weights, history: &[u32], tokens: &[u32]) -> Result<Vec<u8>> {
        match self {
            Self::Remote(remote) => remote
                .lock()
                .map_err(|_| anyhow::anyhow!("n-gram client lock poisoned"))?
                .rows(history, tokens),
            Self::Local(index) => index.rows(weights, history, tokens),
        }
    }
}

struct Recurrent {
    fused_rms: bool,
    qkv: Linear,
    z: Linear,
    alpha: Linear,
    beta: Linear,
    out: Linear,
    conv: Tensor<2>,
    norm: Tensor<2>,
    a: Tensor<1>,
    bias: Tensor<1>,
}
struct Full {
    kv_dtype: DType,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    qn: Tensor<2>,
    kn: Tensor<2>,
    indexer: Option<qsa::Indexer>,
}

impl Full {
    fn project_qk(&self, x: &Tensor<2>, _position: usize) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        let seq = x.dims()[0];
        let heads = self.q.0.shape()[1] / 512;
        let qg = self.q.apply(x.clone()).reshape([seq, heads, 512]);
        // Keep the original normalization when sparse attention is active.
        if heads == 24 && seq == 1 && _position < qsa::DENSE_PREFIX && {
            static FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FUSED.get_or_init(|| {
                std::env::var_os("BURN_GGUF_FLASH_FUSED_QK").is_some_and(|value| value == "1")
            }) && crate::kernel::capabilities::row_plane(&x.device()) == Some(32)
        } {
            return qk::prepare(
                qg,
                self.k.apply(x.clone()),
                self.qn.clone(),
                self.kn.clone(),
            );
        }
        let q = rms(
            qg.clone()
                .slice([0..seq, 0..heads, 0..256])
                .reshape([seq * heads, 256]),
            &self.qn,
        );
        let gate = qg
            .slice([0..seq, 0..heads, 256..512])
            .reshape([seq, heads * 256]);
        let k = rms(self.k.apply(x.clone()).reshape([seq * 2, 256]), &self.kn);
        (q, k, gate)
    }
}
enum Attention {
    Recurrent(Recurrent),
    Full(Full),
}
#[derive(Clone)]
enum State {
    Recurrent(Tensor<2>, Tensor<3>),
    Full(Tensor<4>, Tensor<4>, qsa::Cache),
}
impl Attention {
    fn load(
        w: &Weights,
        p: &str,
        d: &Device,
        full: bool,
        sparse: bool,
        kv_dtype: DType,
    ) -> Result<Self> {
        let base = format!("{p}.{}", if full { "self_attn" } else { "linear_attn" });
        let proj = |n: &str| Linear::load(w, &format!("{base}.{n}.weight"), d);
        let vec = |n: &str| -> Result<Tensor<2>> { Ok(row(w.values(&format!("{base}.{n}"))?, d)) };
        Ok(if full {
            Self::Full(Full {
                kv_dtype,
                q: proj("q_proj")?,
                k: proj("k_proj")?,
                v: proj("v_proj")?,
                out: proj("o_proj")?,
                qn: vec("q_norm.weight")? + 1.,
                kn: vec("k_norm.weight")? + 1.,
                indexer: sparse
                    .then(|| qsa::Indexer::load(w, &format!("{base}.indexer"), d))
                    .transpose()?,
            })
        } else {
            let values = w.config["text_config"]["linear_num_value_heads"]
                .as_u64()
                .context("missing value head count")? as usize;
            Self::Recurrent(Recurrent {
                fused_rms: w.gguf.is_some(),
                qkv: proj("in_proj_qkv")?,
                z: proj("in_proj_z")?,
                alpha: proj("in_proj_a")?,
                beta: proj("in_proj_b")?,
                out: proj("out_proj")?,
                conv: vec("conv1d.weight")?.reshape([(32 + values) * 128, 4]),
                norm: vec("norm.weight")?,
                a: -vec("A_log")?.exp().reshape([values]),
                bias: vec("dt_bias")?.reshape([values]),
            })
        })
    }
    fn apply(
        &self,
        x: Tensor<2>,
        past: &mut Option<State>,
        pos: usize,
        kv_capacity: usize,
    ) -> Result<Tensor<2>> {
        use super::qwen35::kernel as gdn;
        use crate::kernel::attention as attn;
        let d = x.device();
        let seq = x.dims()[0];
        Ok(match self {
            Self::Recurrent(m) => {
                let [values] = m.a.dims();
                let channels = m.conv.dims()[0];
                let (hist, state) = match past.take() {
                    Some(State::Recurrent(h, s)) => (h, s),
                    None => (
                        Tensor::zeros([channels, 3], &d),
                        Tensor::zeros([values, 128, 128], &d),
                    ),
                    _ => unreachable!(),
                };
                let (qkv, hist) = gdn::conv(
                    m.qkv.apply(x.clone()).reshape([1, seq, channels]),
                    m.conv.clone(),
                    hist,
                );
                let (alpha, beta) = m.alpha.0.decode_pair(&m.beta.0, x.clone());
                let (y, state) = gdn::delta_grouped(
                    qkv,
                    alpha.reshape([1, seq, values]),
                    beta.reshape([1, seq, values]),
                    m.a.clone(),
                    m.bias.clone(),
                    state,
                    16,
                    1e-6,
                );
                *past = Some(State::Recurrent(hist, state));
                let y = y.reshape([seq * values, 128]);
                let normalized = if seq == 1 && !m.fused_rms {
                    rms_decode(y, &m.norm)
                } else {
                    rms_fused(y, &m.norm)
                };
                m.out.apply(
                    normalized.reshape([seq, values * 128]) * activation::sigmoid(m.z.apply(x)),
                )
            }
            Self::Full(m) => {
                let (q, k, g) = m.project_qk(&x, pos);
                let v = m.v.apply(x.clone()).reshape([1, seq, 512]);
                let heads = g.dims()[1] / 256;
                let q = gdn::rope(q.reshape([1, seq, heads * 256]), heads, 256, 64, pos, 1e7);
                let k = gdn::rope(k.reshape([1, seq, 512]), 2, 256, 64, pos, 1e7);
                let (ok, ov, mut index_cache) = match past.take() {
                    Some(State::Full(k, v, index_cache)) => {
                        let (k, v) = if pos + seq > k.dims()[2] {
                            attn::cache_resize(k, v, kv_capacity, pos)
                        } else {
                            (k, v)
                        };
                        (k, v, index_cache)
                    }
                    None => (
                        Tensor::zeros([1, 2, kv_capacity, 256], (&d, m.kv_dtype)),
                        Tensor::zeros([1, 2, kv_capacity, 256], (&d, m.kv_dtype)),
                        qsa::Cache::default(),
                    ),
                    _ => unreachable!(),
                };
                let (k, v) = attn::cache_write(k, v, ok, ov, pos, 0.);
                let dense = |query: Tensor<3>, keys| {
                    // Decode can use the KV cache directly without expanding head groups.
                    let attend = if query.dims()[1] == 1 {
                        attn::gqa
                    } else {
                        attn::gqa_batched
                    };
                    attend(query, k.clone(), v.clone(), heads, 2, 256, pos, 0, 0, keys)
                };
                let index_query = m
                    .indexer
                    .as_ref()
                    .map(|idx| idx.append(x, pos, &mut index_cache));
                let prefix = qsa::DENSE_PREFIX.saturating_sub(pos).min(seq);
                let y = if prefix == seq {
                    dense(q, pos + seq)
                } else {
                    let indexer = m.indexer.as_ref().expect("long context requires QSA");
                    let sparse = indexer.attend(
                        &index_cache,
                        index_query.unwrap().slice([prefix..seq, 0..512]),
                        q.clone().slice([0..1, prefix..seq, 0..heads * 256]),
                        k.clone(),
                        v.clone(),
                        pos + prefix,
                    )?;
                    if prefix == 0 {
                        sparse
                    } else {
                        Tensor::cat(
                            vec![
                                dense(q.slice([0..1, 0..prefix, 0..heads * 256]), pos + prefix),
                                sparse,
                            ],
                            1,
                        )
                    }
                };
                *past = Some(State::Full(k, v, index_cache));
                m.out
                    .apply(y.reshape([seq, heads * 256]) * activation::sigmoid(g))
            }
        })
    }
}

struct Block {
    am: Mixer,
    fm: Mixer,
    attention: Attention,
    router: Linear,
    sg: Linear,
    su: Linear,
    sd: Linear,
    sw: Linear,
}
impl Block {
    fn before_ffn(
        &self,
        h: Tensor<2>,
        state: &mut Option<State>,
        position: usize,
        kv_capacity: usize,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        let (x, inject) = self.am.mix(h.clone());
        let h = h + self.attention.apply(x, state, position, kv_capacity)? * inject.unwrap();
        let (x, inject) = self.fm.mix(h.clone());
        Ok((h, x, inject.unwrap()))
    }

    fn router_shared(&self, x: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        if x.dims()[0] == 1 && self.router.0.is_q8() {
            let (router, weight) = self.router.0.decode_pair(&self.sw.0, x.clone());
            let (gate, up) = self.sg.0.decode_pair(&self.su.0, x);
            return (
                router,
                self.sd.apply(activation::silu(gate) * up) * activation::sigmoid(weight),
            );
        }
        (self.router.apply(x.clone()), self.shared(x))
    }

    fn shared(&self, x: Tensor<2>) -> Tensor<2> {
        self.sd
            .apply(activation::silu(self.sg.apply(x.clone())) * self.su.apply(x.clone()))
            * activation::sigmoid(self.sw.apply(x.clone()))
    }
}
fn routes(logits: &[f32], l: usize) -> Result<Vec<(usize, f32)>> {
    let logits: &[f32; 512] = logits.try_into().context("expected 512 router logits")?;
    ensure!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite router at layer {l}"
    );
    let mut ranks = std::array::from_fn::<_, 512, _>(|id| (id, logits[id]));
    ranks.select_nth_unstable_by(10, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let top = &mut ranks[..10];
    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let max = top[0].1;
    let scores = std::array::from_fn::<_, 10, _>(|i| (top[i].1 - max).exp());
    let z: f32 = scores.iter().copied().sum();
    Ok(top
        .iter()
        .zip(scores)
        .map(|(&(id, _), score)| (id, score / z))
        .collect())
}
/// Single-sequence Flash-Next text inference with incremental sparse attention.
pub struct FlashNext {
    pub weights: Weights,
    blocks: Vec<Block>,
    head_mix: Mixer,
    head: Option<Linear>,
    ple: Ple,
    ple_layer: usize,
    device: Device,
    context: usize,
}
#[derive(Clone)]
pub struct FlashNextCache {
    states: Vec<Option<State>>,
    ple: std::collections::VecDeque<Tensor<2>>,
    ids: Vec<u32>,
    exclusive_initial_kv: Option<usize>,
}
/// Allocate in powers of two to leave room for decode and later chat turns.
fn kv_capacity_for(tokens: usize, context: usize) -> usize {
    tokens
        .max(2048)
        .checked_next_power_of_two()
        .unwrap_or(context)
        .min(context)
}

impl FlashNextCache {
    /// First allocation planned for each full attention layer of an exclusive session.
    pub fn initial_kv_capacity(&self) -> Option<usize> {
        self.exclusive_initial_kv
    }

    fn kv_capacity(&self, end: usize, context: usize) -> usize {
        self.exclusive_initial_kv
            .unwrap_or(0)
            .max(kv_capacity_for(end, context))
    }

    fn position(&self) -> Result<usize> {
        ensure!(
            !self.states.is_empty(),
            "exclusive update failed; create a new cache"
        );
        Ok(self.ids.len())
    }

    /// Borrowed snapshots retain their previous state on errors. An exclusive
    /// session instead transfers the state to the operation until it commits.
    fn working_state(&mut self) -> Self {
        if self.exclusive_initial_kv.is_none() {
            return self.clone();
        }
        std::mem::replace(
            self,
            Self {
                states: Vec::new(),
                ids: Vec::new(),
                ple: Default::default(),
                exclusive_initial_kv: None,
            },
        )
    }
}

#[cfg(test)]
mod owned_cache_tests {
    use super::*;

    #[test]
    fn discard_on_error_and_preserve_rollback_in_default_mode() {
        fn cache(initial_kv: Option<usize>) -> FlashNextCache {
            FlashNextCache {
                states: vec![None; 48],
                ple: Default::default(),
                ids: vec![11, 12],
                exclusive_initial_kv: initial_kv,
            }
        }
        let mut ordinary = cache(None);
        let mut draft = ordinary.working_state();
        draft.ids.push(13);
        drop(draft);
        assert_eq!(ordinary.position().unwrap(), 2);

        let mut session = cache(Some(32768));
        let mut draft = session.working_state();
        assert!(session.position().is_err());
        draft.ids.push(13);
        session = draft;
        assert_eq!(session.position().unwrap(), 3);
        assert_eq!(session.initial_kv_capacity(), Some(32768));
        drop(session.working_state());
        assert!(session.position().is_err());
    }

    #[test]
    fn first_prompt_reserve_and_later_growth_obey_model_context() {
        let checkpoint = 262144;
        assert_eq!(kv_capacity_for(17, checkpoint), 2048);
        assert_eq!(kv_capacity_for(32650, checkpoint), 32768);
        assert_eq!(kv_capacity_for(32769, checkpoint), 65536);
        assert_eq!(kv_capacity_for(8800, 9000), 9000);
        assert_eq!(kv_capacity_for(127, 128), 128);
    }
}

fn read_route_device(logits: Tensor<2>, x: Tensor<2>) -> Result<(TensorData, Tensor<2>)> {
    Ok((logits.try_into_data()?, x))
}

fn read_route_host(logits: Tensor<2>, x: Tensor<2>) -> Result<(TensorData, TensorData)> {
    let [logits, input] = Transaction::default()
        .register(logits)
        .register(x)
        .try_execute()?
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected router logits and activations"))?;
    Ok((logits, input))
}

/// Device-side routing results for a full attention tile.
pub struct PrefillRoutes {
    layer: usize,
    logits: Tensor<2>,
    input: Tensor<2>,
}

impl PrefillRoutes {
    /// Read corresponding contiguous rows of activations and routing scores.
    pub fn read_rows(
        &self,
        first: usize,
        rows: usize,
    ) -> Result<(TensorData, Vec<Vec<(usize, f32)>>)> {
        let [total, width] = self.input.dims();
        ensure!(
            rows > 0 && first <= total && rows <= total - first,
            "invalid prefill rows"
        );
        let (logits, input) = if rows == total {
            read_route_host(self.logits.clone(), self.input.clone())?
        } else {
            read_route_host(
                self.logits.clone().slice([first..first + rows, 0..512]),
                self.input.clone().slice([first..first + rows, 0..width]),
            )?
        };
        Ok((input, select_routes(&logits, self.layer)?))
    }
}

fn select_routes(logits: &TensorData, layer: usize) -> Result<Vec<Vec<(usize, f32)>>> {
    logits
        .as_slice::<f32>()?
        .chunks_exact(512)
        .map(|scores| routes(scores, layer))
        .collect()
}

impl FlashNext {
    pub fn open(dir: &std::path::Path, device: &Device, context: usize) -> Result<Self> {
        Self::load(dir, device, context, false, None, None, true)
    }
    pub fn open_bf16(dir: &std::path::Path, device: &Device, context: usize) -> Result<Self> {
        Self::load(dir, device, context, true, None, None, true)
    }
    pub fn open_cached(
        dir: &std::path::Path,
        device: &Device,
        context: usize,
        packed: &std::path::Path,
    ) -> Result<Self> {
        Self::load(dir, device, context, false, Some(packed), None, true)
    }

    /// Open the frontend with n-gram rows supplied by a remote lookup service.
    pub fn open_with_ngram_server(
        dir: &std::path::Path,
        device: &Device,
        context: usize,
        packed: Option<&std::path::Path>,
        server: std::net::SocketAddr,
    ) -> Result<Self> {
        Self::load(dir, device, context, false, packed, Some(server), true)
    }
    /// Open without a resident vocabulary projection. Forward methods return
    /// the normalized output-head input for external projection.
    pub fn open_sharded_head(
        dir: &std::path::Path,
        device: &Device,
        context: usize,
        packed: Option<&std::path::Path>,
        ngram_server: Option<std::net::SocketAddr>,
    ) -> Result<Self> {
        Self::load(dir, device, context, false, packed, ngram_server, false)
    }

    pub fn packed_head_weights(&self) -> Result<Vec<u8>> {
        self.weights.q4_0("lm_head.weight", 2560)
    }

    fn readout(&self, hidden: Tensor<2>) -> Tensor<2> {
        let (input, _) = self.head_mix.mix(hidden);
        match &self.head {
            Some(head) => head.apply(input),
            None => input,
        }
    }

    fn load(
        dir: &std::path::Path,
        device: &Device,
        context: usize,
        bf16: bool,
        packed: Option<&std::path::Path>,
        ngram_server: Option<std::net::SocketAddr>,
        local_head: bool,
    ) -> Result<Self> {
        ensure!(
            crate::kernel::capabilities::row_plane(device).is_some()
                && crate::kernel::attention::supports_gqa(device, 256),
            "Flash-Next requires CubeCL fixed planes and 256-thread GQA"
        );
        let mut w = Weights::open_with_cache(dir, packed)?;
        w.bf16_projections = bf16;
        let c = &w.config["text_config"];
        for (key, value) in [
            ("hidden_size", 2560),
            ("hc_count", 4),
            ("hc_lowrank", 320),
            ("num_experts", 512),
            ("num_experts_per_tok", 10),
            ("num_hidden_layers", 48),
            ("moe_intermediate_size", 640),
            ("indexer_budget", 2048),
            ("indexer_n_heads", 4),
            ("indexer_kv_heads", 1),
            ("indexer_head_dim", 128),
            ("linear_num_value_heads", 48),
            ("linear_num_key_heads", 16),
            ("linear_key_head_dim", 128),
            ("linear_value_head_dim", 128),
            ("linear_conv_kernel_dim", 4),
            ("num_attention_heads", 24),
            ("num_key_value_heads", 2),
            ("head_dim", 256),
            ("indexer_compress_ratio", 4),
            ("ngram_size", 3),
            ("heads_per_ngram", 8),
            ("split_ngram_parts", 128),
            ("ple_conv_kernel_size", 4),
            ("ple_embed_dim", 2560),
        ] {
            ensure!(c[key].as_u64() == Some(value), "unsupported {key}");
        }
        ensure!(
            c["rms_norm_eps"].as_f64() == Some(1e-6)
                && c["rope_parameters"]["partial_rotary_factor"].as_f64() == Some(0.25)
                && c["rope_parameters"]["rope_theta"].as_f64() == Some(1e7),
            "unsupported RMS/RoPE settings"
        );
        ensure!(
            c["output_gate_type"] == "sigmoid",
            "unsupported recurrent output gate"
        );
        let max_context = c["max_position_embeddings"]
            .as_u64()
            .context("missing Flash-Next context")?;
        ensure!(
            context > 0 && context as u64 <= max_context,
            "Flash-Next context must be in 1..={max_context}"
        );
        Self::from_weights(w, device, context, ngram_server, local_head, DType::F32)
    }

    fn from_weights(
        w: Weights,
        device: &Device,
        context: usize,
        ngram_server: Option<std::net::SocketAddr>,
        local_head: bool,
        kv_dtype: DType,
    ) -> Result<Self> {
        let c = &w.config["text_config"];
        let mut blocks = Vec::new();
        let mut ple_layer = None;
        for l in 0..c["num_hidden_layers"]
            .as_u64()
            .context("missing layer count")? as usize
        {
            let p = format!("model.language_model.layers.{l}");
            if w.contains(&format!("{p}.ple.key_proj.weight")) {
                ensure!(ple_layer.replace(l).is_none(), "multiple PLE layers");
            }
            let mix =
                |n: &str| Mixer::load(&w, &format!("{p}.{n}_hyper_connection"), device, false);
            let lin = |n: &str| Linear::load(&w, &format!("{p}.mlp.{n}.weight"), device);
            let full = match c["layer_types"][l].as_str() {
                Some("linear_attention") => false,
                Some("full_attention") => true,
                _ => anyhow::bail!("unknown attention type"),
            };
            blocks.push(Block {
                am: mix("attn")?,
                fm: mix("mlp")?,
                attention: Attention::load(
                    &w,
                    &p,
                    device,
                    full,
                    context > qsa::DENSE_PREFIX,
                    kv_dtype,
                )?,
                router: lin("gate")?,
                sg: lin("shared_expert.gate_proj")?,
                su: lin("shared_expert.up_proj")?,
                sd: lin("shared_expert.down_proj")?,
                sw: lin("shared_expert_gate")?,
            });
        }
        let ple_layer = ple_layer.context("missing PLE weights")?;
        let head_mix = Mixer::load(
            &w,
            "model.language_model.hyper_connection_mixer",
            device,
            true,
        )?;
        let head = local_head
            .then(|| Linear::load(&w, "lm_head.weight", device))
            .transpose()?;
        let ple = Ple::load(
            &w,
            &format!("model.language_model.layers.{ple_layer}.ple"),
            device,
            ngram_server,
        )?;
        w.log_packed_cache();
        Ok(Self {
            head_mix,
            head,
            ple,
            ple_layer,
            blocks,
            device: device.clone(),
            context,
            weights: w,
        })
    }
    pub fn new_cache(&self) -> FlashNextCache {
        FlashNextCache {
            states: (0..self.blocks.len()).map(|_| None).collect(),
            exclusive_initial_kv: None,
            ids: Vec::new(),
            ple: Default::default(),
        }
    }

    /// An exclusive routed session transfers its KV state through each forward
    /// pass. If that pass fails, discard the session. The first prompt reserves
    /// room for its chunked prefill; following turns can grow to model context.
    pub fn new_exclusive_cache(&self, prompt_tokens: usize) -> FlashNextCache {
        FlashNextCache {
            exclusive_initial_kv: Some(kv_capacity_for(prompt_tokens, self.context)),
            ..self.new_cache()
        }
    }

    fn embedding(&self, token: u32) -> Result<Tensor<2>> {
        let table = self
            .weights
            .raw("model.language_model.embed_tokens.weight", Dtype::BF16)?;
        let off = token as usize * 5120;
        Ok(row(
            decode(table.get(off..off + 5120).context("invalid token")?),
            &self.device,
        )
        .expand([4, 2560]))
    }
    fn before_experts(
        &self,
        l: usize,
        pos: usize,
        mut h: Tensor<2>,
        cache: &mut FlashNextCache,
    ) -> Result<(Tensor<2>, Tensor<2>, Tensor<2>)> {
        let b = &self.blocks[l];
        if l == self.ple_layer {
            let embedding =
                self.ple
                    .ngrams(&self.weights, &cache.ids[..pos], &cache.ids[pos..=pos])?;
            h = self.ple.apply(&embedding, h, &mut cache.ple);
        }
        let kv_capacity = cache.kv_capacity(pos + 1, self.context);
        b.before_ffn(h, &mut cache.states[l], pos, kv_capacity)
    }
    /// Append one prompt chunk and return logits for its final position. The callback
    /// receives all rows routed to one expert in this layer, in token order.
    pub fn prefill(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        mut expert: impl FnMut(usize, usize, &Weights, Tensor<2>) -> Result<Tensor<2>>,
    ) -> Result<Tensor<2>> {
        self.prefill_grouped(tokens, cache, |layer, batches| {
            batches
                .into_iter()
                .map(|(id, x)| expert(layer, id, &self.weights, x))
                .collect()
        })
    }

    /// Execute all expert groups in a layer together. Return one result per
    /// input group in the supplied order, even when dispatch completes out of order.
    pub fn prefill_grouped(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        mut experts: impl FnMut(usize, Vec<(usize, Tensor<2>)>) -> Result<Vec<Tensor<2>>>,
    ) -> Result<Tensor<2>> {
        self.prefill_grouped_traced(tokens, cache, |layer, _, batches| experts(layer, batches))
    }

    /// Like grouped prefill, with the exact router assignments in token order.
    pub fn prefill_grouped_traced(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        mut experts: impl FnMut(
            usize,
            &[Vec<(usize, f32)>],
            Vec<(usize, Tensor<2>)>,
        ) -> Result<Vec<Tensor<2>>>,
    ) -> Result<Tensor<2>> {
        self.prefill_ffn(
            tokens,
            cache,
            read_route_device,
            |l, _, inputs, selected, shared| {
                let mut groups = vec![Vec::new(); 512];
                for (i, row) in selected.iter().enumerate() {
                    for (rank, &(id, weight)) in row.iter().enumerate() {
                        groups[id].push((i, rank, weight));
                    }
                }
                // Keep router rank order when accumulating each token's contributions.
                let mut routed = vec![vec![None; 10]; tokens.len()];
                let groups: Vec<_> = groups
                    .into_iter()
                    .enumerate()
                    .filter(|(_, g)| !g.is_empty())
                    .collect();
                let batches = groups
                    .iter()
                    .map(|(id, group)| {
                        (
                            *id,
                            Tensor::cat(
                                group.iter().map(|&(i, _, _)| inputs[i].clone()).collect(),
                                0,
                            ),
                        )
                    })
                    .collect();
                let outputs = experts(l, selected, batches)?;
                ensure!(
                    outputs.len() == groups.len(),
                    "wrong number of expert results at layer {l}"
                );
                for ((id, group), out) in groups.into_iter().zip(outputs) {
                    ensure!(
                        out.dims() == [group.len(), 2560],
                        "invalid batch output for expert {id} at layer {l}"
                    );
                    for (j, (i, rank, weight)) in group.into_iter().enumerate() {
                        routed[i][rank] = Some(out.clone().slice([j..j + 1, 0..2560]) * weight);
                    }
                }
                Ok(routed
                    .into_iter()
                    .enumerate()
                    .map(|(i, contributions)| {
                        let mut f = shared.clone().slice([i..i + 1, 0..2560]);
                        for contribution in contributions {
                            f = f + contribution.unwrap();
                        }
                        f
                    })
                    .collect())
            },
        )
    }

    /// Supply the complete weighted routed FFN for a prompt chunk at each layer.
    /// The rows of x and the router assignments are both in token order.
    pub fn prefill_routed(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        expert_sum: impl FnMut(usize, Tensor<2>, &[Vec<(usize, f32)>]) -> Result<Tensor<2>>,
    ) -> Result<Tensor<2>> {
        self.prefill_routed_with(tokens, cache, read_route_device, expert_sum)
    }

    /// Supply a routed FFN with activations read together with the router logits.
    pub fn prefill_routed_host(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        batched: bool,
        expert_sum: impl FnMut(usize, TensorData, &[Vec<(usize, f32)>]) -> Result<Tensor<2>>,
    ) -> Result<Tensor<2>> {
        if batched && tokens.len() > 1 {
            self.prefill_routed_batched_with(tokens, cache, read_route_host, expert_sum)
        } else {
            self.prefill_routed_with(tokens, cache, read_route_host, expert_sum)
        }
    }

    fn prefill_routed_with<A>(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        read: impl Fn(Tensor<2>, Tensor<2>) -> Result<(TensorData, A)>,
        mut expert_sum: impl FnMut(usize, A, &[Vec<(usize, f32)>]) -> Result<Tensor<2>>,
    ) -> Result<Tensor<2>> {
        self.prefill_ffn(tokens, cache, read, |l, x, _, routes, shared| {
            let out = expert_sum(l, x, routes)?;
            ensure!(
                out.dims() == shared.dims(),
                "invalid routed output at layer {l}"
            );
            let f = shared + out;
            if routes.len() == 1 {
                return Ok(vec![f]);
            }
            Ok((0..routes.len())
                .map(|i| f.clone().slice([i..i + 1, 0..2560]))
                .collect())
        })
    }

    /// Run shared attention, routing, and hyper-connections on an entire prompt chunk.
    pub fn prefill_routed_batched(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        expert_sum: impl FnMut(usize, Tensor<2>, &[Vec<(usize, f32)>]) -> Result<Tensor<2>>,
    ) -> Result<Tensor<2>> {
        self.prefill_routed_batched_with(tokens, cache, read_route_device, expert_sum)
    }

    fn prefill_routed_batched_with<A>(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        read: impl Fn(Tensor<2>, Tensor<2>) -> Result<(TensorData, A)>,
        mut expert_sum: impl FnMut(usize, A, &[Vec<(usize, f32)>]) -> Result<Tensor<2>>,
    ) -> Result<Tensor<2>> {
        self.prefill_batched_using(tokens, cache, |layer, block, logits, x| {
            let shared = block.shared(x.clone());
            let (logits, input) = read(logits, x)?;
            let selected = select_routes(&logits, layer)?;
            Ok((shared, expert_sum(layer, input, &selected)?))
        })
    }

    /// Keep the attention tile intact and let the caller stream expert rows.
    /// Run the shared expert using the supplied hook while the rows are in flight.
    pub fn prefill_routed_stream(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        mut experts: impl FnMut(
            usize,
            &PrefillRoutes,
            &mut dyn FnMut() -> Result<()>,
        ) -> Result<Tensor<2>>,
    ) -> Result<Tensor<2>> {
        self.prefill_batched_using(tokens, cache, |layer, block, logits, x| {
            let mut shared = None;
            let sum = experts(
                layer,
                &PrefillRoutes {
                    layer,
                    logits,
                    input: x.clone(),
                },
                &mut || {
                    shared = Some(block.shared(x.clone()));
                    self.device.flush()?;
                    Ok(())
                },
            )?;
            Ok((shared.context("shared expert was not submitted")?, sum))
        })
    }

    fn prefill_batched_using(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        mut experts: impl FnMut(usize, &Block, Tensor<2>, Tensor<2>) -> Result<(Tensor<2>, Tensor<2>)>,
    ) -> Result<Tensor<2>> {
        let (mut hidden, mut next, start) = self.begin_batch(tokens, cache)?;
        let seq = tokens.len();
        for (layer, block) in self.blocks.iter().enumerate() {
            let (hidden_before_ffn, inject, logits, x) =
                self.route_batch_device(layer, start, hidden, &mut next)?;
            let (shared, routed) = experts(layer, block, logits, x)?;
            ensure!(
                routed.dims() == [seq, 2560],
                "invalid routed output at layer {layer}"
            );
            hidden = hidden_before_ffn + (shared + routed).reshape([seq, 1, 2560]) * inject;
        }
        let last = hidden
            .slice([seq - 1..seq, 0..4, 0..2560])
            .reshape([4, 2560]);
        let out = self.readout(last);
        *cache = next;
        Ok(out)
    }

    fn begin_batch(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
    ) -> Result<(Tensor<3>, FlashNextCache, usize)> {
        let start = cache.position()?;
        let seq = tokens.len();
        ensure!(
            seq > 0 && seq <= self.context - start,
            "empty chunk or context exceeded"
        );
        let device = self.head_mix.gamma.device();
        let table = self
            .weights
            .raw("model.language_model.embed_tokens.weight", Dtype::BF16)?;
        let mut embeds = Vec::with_capacity(seq * 2560);
        for &token in tokens {
            let offset = token as usize * 5120;
            embeds.extend(decode(
                table.get(offset..offset + 5120).context("invalid token")?,
            ));
        }
        let hidden = Tensor::<3>::from_data(TensorData::new(embeds, [seq, 1, 2560]), &device)
            .expand([seq, 4, 2560]);
        let mut next = cache.working_state();
        next.ids.extend_from_slice(tokens);
        Ok((hidden, next, start))
    }

    fn route_batch<A>(
        &self,
        layer: usize,
        start: usize,
        hidden: Tensor<3>,
        next: &mut FlashNextCache,
        read: impl Fn(Tensor<2>, Tensor<2>) -> Result<(TensorData, A)>,
    ) -> Result<(Tensor<3>, Tensor<3>, Tensor<2>, A, Vec<Vec<(usize, f32)>>)> {
        let (hidden, inject, logits, x) = self.route_batch_device(layer, start, hidden, next)?;
        let shared = self.blocks[layer].shared(x.clone());
        let (logits, x) = read(logits, x)?;
        Ok((hidden, inject, shared, x, select_routes(&logits, layer)?))
    }

    fn route_batch_device(
        &self,
        layer: usize,
        start: usize,
        mut hidden: Tensor<3>,
        next: &mut FlashNextCache,
    ) -> Result<(Tensor<3>, Tensor<3>, Tensor<2>, Tensor<2>)> {
        let seq = hidden.dims()[0];
        let block = &self.blocks[layer];
        let device = self.device.clone();
        if layer == self.ple_layer {
            const PLE_GROUP: usize = 24;
            let embeddings = self.ple.ngrams(
                &self.weights,
                &next.ids[..start],
                &next.ids[start..start + seq],
            )?;
            let mut groups = Vec::new();
            let mut positions = Vec::with_capacity(seq.min(PLE_GROUP));
            for (i, embedding) in embeddings.chunks_exact(ngram::TOKEN_BYTES).enumerate() {
                let h = hidden
                    .clone()
                    .slice([i..i + 1, 0..4, 0..2560])
                    .reshape([4, 2560]);
                let h = self.ple.apply(embedding, h, &mut next.ple);
                positions.push(h.reshape([1, 4, 2560]));
                if seq > PLE_GROUP && positions.len() == PLE_GROUP {
                    groups.push(Tensor::cat(std::mem::take(&mut positions), 0));
                    // Keep the tokenwise PLE graph within CUDA's argument limit.
                    device.sync()?;
                }
            }
            if !positions.is_empty() {
                groups.push(Tensor::cat(positions, 0));
            }
            hidden = Tensor::cat(groups, 0);
        }
        let (mixed, inject) = block.am.mix_batch(hidden.clone());
        let kv_capacity = next.kv_capacity(start + seq, self.context);
        let attn = block
            .attention
            .apply(mixed, &mut next.states[layer], start, kv_capacity)?;
        hidden = hidden + attn.reshape([seq, 1, 2560]) * inject;
        let (x, inject) = block.fm.mix_batch(hidden.clone());
        let logits = block.router.apply(x.clone());
        Ok((hidden, inject, logits, x))
    }

    /// Pipeline causal row tiles through pairs of transformer layers.
    /// Submit returns a deferred expert sum so two adjacent layers can be in flight.
    pub fn prefill_routed_wavefront<P>(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        tile: usize,
        submit: impl FnMut(usize, TensorData, &[Vec<(usize, f32)>]) -> Result<P>,
        finish: impl FnMut(P) -> Result<Tensor<2>>,
    ) -> Result<Tensor<2>> {
        self.prefill_routed_wavefront_with_depth(tokens, cache, (tile, 2), submit, finish)
    }

    /// Pipeline causal row tiles through consecutive groups of layers.
    pub fn prefill_routed_wavefront_with_depth<P>(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        (tile, depth): (usize, usize),
        mut submit: impl FnMut(usize, TensorData, &[Vec<(usize, f32)>]) -> Result<P>,
        mut finish: impl FnMut(P) -> Result<Tensor<2>>,
    ) -> Result<Tensor<2>> {
        ensure!(tile > 0, "empty prefill tile");
        ensure!(depth >= 2, "wavefront needs at least two layers");
        let (mut hidden, mut next, start) = self.begin_batch(tokens, cache)?;
        let seq = tokens.len();
        let tiles = seq.div_ceil(tile);
        for first_layer in (0..self.blocks.len()).step_by(depth) {
            let layers = (self.blocks.len() - first_layer).min(depth);
            let mut stage = |layer, first, h, next: &mut FlashNextCache| {
                let (residual, inject, shared, x, selected) =
                    self.route_batch(layer, start + first, h, next, read_route_host)?;
                Ok::<_, anyhow::Error>((residual, inject, shared, submit(layer, x, &selected)?))
            };
            let mut combine =
                |(residual, inject, shared, job): (Tensor<3>, Tensor<3>, Tensor<2>, P)| {
                    let out = finish(job)?;
                    let [rows, width] = shared.dims();
                    ensure!(out.dims() == [rows, width], "invalid wavefront expert sum");
                    Ok::<_, anyhow::Error>(
                        residual + (shared + out).reshape([rows, 1, width]) * inject,
                    )
                };
            let mut outputs = Vec::with_capacity(tiles);
            let mut pending = (0..layers).map(|_| None).collect::<Vec<_>>();
            // Each diagonal advances each layer by one tile, from the deepest
            // layer to the first. This consumes the previous layer's result
            // before submitting that layer's next tile.
            for diagonal in 0..tiles + layers - 1 {
                for layer in (0..layers).rev() {
                    let Some(index) = diagonal.checked_sub(layer).filter(|&index| index < tiles)
                    else {
                        continue;
                    };
                    let first = index * tile;
                    let input = if layer == 0 {
                        hidden
                            .clone()
                            .slice([first..(first + tile).min(seq), 0..4, 0..2560])
                    } else {
                        combine(
                            pending[layer - 1]
                                .take()
                                .context("missing wavefront tile")?,
                        )?
                    };
                    pending[layer] = Some(stage(first_layer + layer, first, input, &mut next)?);
                }
                if let Some(output) = pending[layers - 1].take() {
                    outputs.push(combine(output)?);
                }
            }
            hidden = Tensor::cat(outputs, 0);
        }
        let last = hidden
            .slice([seq - 1..seq, 0..4, 0..2560])
            .reshape([4, 2560]);
        let out = self.readout(last);
        *cache = next;
        Ok(out)
    }

    fn prefill_ffn<A>(
        &self,
        tokens: &[u32],
        cache: &mut FlashNextCache,
        read: impl Fn(Tensor<2>, Tensor<2>) -> Result<(TensorData, A)>,
        mut ffn: impl FnMut(
            usize,
            A,
            &[Tensor<2>],
            &[Vec<(usize, f32)>],
            Tensor<2>,
        ) -> Result<Vec<Tensor<2>>>,
    ) -> Result<Tensor<2>> {
        let start = cache.position()?;
        ensure!(
            !tokens.is_empty() && tokens.len() <= self.context - start,
            "empty chunk or context exceeded"
        );
        let mut hidden = tokens
            .iter()
            .map(|&t| self.embedding(t))
            .collect::<Result<Vec<_>>>()?;
        let mut next = cache.working_state();
        next.ids.extend_from_slice(tokens);
        for (l, block) in self.blocks.iter().enumerate() {
            let mut inputs = Vec::with_capacity(tokens.len());
            let mut residuals = Vec::with_capacity(tokens.len());

            for (i, h) in hidden.drain(..).enumerate() {
                let (h, x, inject) = self.before_experts(l, start + i, h, &mut next)?;
                inputs.push(x);
                residuals.push((h, inject));
            }
            let x = match inputs.as_slice() {
                [one] => one.clone(),
                _ => Tensor::cat(inputs.clone(), 0),
            };
            let (logits, shared) = block.router_shared(x.clone());
            let (logits, x) = read(logits, x)?;
            let selected = logits
                .as_slice::<f32>()?
                .chunks_exact(512)
                .map(|scores| routes(scores, l))
                .collect::<Result<Vec<_>>>()?;
            let outputs = ffn(l, x, &inputs, &selected, shared)?;
            ensure!(
                outputs.len() == residuals.len(),
                "invalid FFN row count at layer {l}"
            );
            for ((h, inject), f) in residuals.into_iter().zip(outputs) {
                hidden.push(h + f * inject);
            }
        }
        let out = self.readout(hidden.pop().unwrap());
        *cache = next;
        Ok(out)
    }
    pub fn step(
        &self,
        token: u32,
        cache: &mut FlashNextCache,
        mut expert: impl FnMut(usize, usize, &Weights, Tensor<2>) -> Result<Tensor<2>>,
    ) -> Result<Tensor<2>> {
        let pos = cache.position()?;
        ensure!(pos < self.context, "context exceeded");
        let mut h = self.embedding(token)?;
        cache.ids.push(token);
        for (l, b) in self.blocks.iter().enumerate() {
            let (residual, x, inject) = self.before_experts(l, pos, h, cache)?;
            let logits = b.router.apply(x.clone()).to_data().try_to_vec::<f32>()?;
            let mut f = b.shared(x.clone());
            for (id, weight) in routes(&logits, l)? {
                f = f + expert(l, id, &self.weights, x.clone())? * weight;
            }
            h = residual + f * inject;
            if pos == 0
                && let Some(path) = std::env::var_os("FLASH_NEXT_TRACE")
            {
                let values = h.clone().to_data().try_to_vec::<f32>()?;
                std::fs::write(
                    std::path::Path::new(&path).join(format!("l_out-{l}.f32")),
                    values
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<_>>(),
                )?;
            }
        }
        Ok(self.readout(h))
    }
}
