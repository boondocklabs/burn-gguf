//! Differentiable Qwen3.5 text execution. Burn owns the backward graph.
//! Packed projections use native GGUF forward/input-gradient kernels; the
//! training attention/recurrence uses differentiable Burn tensor operations.
use super::*;
use crate::packed::PackedWeight;
use burn::{
    module::{Module, Param},
    tensor::{Bool, TensorData},
};

impl Qwen35 {
    /// A zero-copy parameter view on the plain backend. Validation must not
    /// retain recurrent states in an autograd graph across records.
    pub fn validation_view(&self) -> Self {
        let mut view = self.clone();
        fn matrix(m: &mut PackedLinear) {
            m.weight = Some(m.weight.as_ref().unwrap().inference_view());
        }
        view.embedding.weight = Some(view.embedding.weight.as_ref().unwrap().inference_view());
        if view.tied_head {
            view.head.weight = view.embedding.weight.clone();
        } else {
            matrix(&mut view.head);
        }
        view.norm = view.norm.valid();
        for b in &mut view.layers {
            b.norm = b.norm.valid();
            b.post_norm = b.post_norm.valid();
            for m in [&mut b.gate, &mut b.up, &mut b.down] {
                matrix(m);
            }
            match &mut b.attention {
                Attention::Full(a) => {
                    for m in [&mut a.qg, &mut a.k, &mut a.v, &mut a.out] {
                        matrix(m);
                    }
                    a.q_norm = a.q_norm.valid();
                    a.k_norm = a.k_norm.valid();
                }
                Attention::Linear(a) => {
                    for m in [&mut a.qkv, &mut a.z, &mut a.alpha, &mut a.beta, &mut a.out] {
                        matrix(m);
                    }
                    a.norm = a.norm.valid();
                    a.conv = a.conv.clone().without_autodiff();
                    a.a = a.a.clone().without_autodiff();
                    a.bias = a.bias.clone().without_autodiff();
                }
            }
        }
        view
    }

    /// Enable full text-model gradients. Load on `Device::cuda(0).autodiff()`
    /// or call this after an inference load. Tied embeddings retain one leaf.
    pub fn enable_training(&mut self) {
        assert!(
            !self.cfg.q8_activations,
            "training requires F32 activations"
        );
        fn matrix(m: &mut PackedLinear) {
            m.weight = Some(m.weight.take().expect("loaded matrix").require_grad());
        }
        fn norm(n: &mut RmsNorm) {
            n.gamma = Param::from_tensor(n.gamma.val().autodiff().require_grad());
        }
        self.embedding.weight = Some(self.embedding.weight.take().unwrap().require_grad());
        if self.tied_head {
            self.head.weight = self.embedding.weight.clone();
        } else {
            matrix(&mut self.head);
        }
        norm(&mut self.norm);
        for b in &mut self.layers {
            norm(&mut b.norm);
            norm(&mut b.post_norm);
            for m in [&mut b.gate, &mut b.up, &mut b.down] {
                matrix(m);
            }
            match &mut b.attention {
                Attention::Full(a) => {
                    for m in [&mut a.qg, &mut a.k, &mut a.v, &mut a.out] {
                        matrix(m);
                    }
                    norm(&mut a.q_norm);
                    norm(&mut a.k_norm);
                }
                Attention::Linear(a) => {
                    for m in [&mut a.qkv, &mut a.z, &mut a.alpha, &mut a.beta, &mut a.out] {
                        matrix(m);
                    }
                    norm(&mut a.norm);
                    a.conv = a.conv.clone().autodiff().require_grad();
                    a.a = a.a.clone().autodiff().require_grad();
                    a.bias = a.bias.clone().autodiff().require_grad();
                }
            }
        }
    }

    /// All-position, cache-free teacher-forced logits. Parameters track
    /// gradients after enable_training; validation_view uses the plain backend.
    pub fn forward_train(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        self.head.forward(self.training_hidden(ids))
    }

    fn training_hidden(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        let [batch, seq] = ids.dims();
        assert_eq!(batch, 1, "one training sequence per forward");
        assert!(seq > 0 && seq <= self.cfg.context);
        let c = &self.cfg;
        let mut x = self.embedding.forward(ids);
        for b in &self.layers {
            let input = b.norm.forward(x.clone());
            let mixed = match &b.attention {
                Attention::Full(a) => full(a, input, c),
                Attention::Linear(a) => recurrent(a, input, c),
            };
            let residual = x + mixed;
            let n = b.post_norm.forward(residual.clone());
            let ff = activation::silu(b.gate.forward(n.clone())) * b.up.forward(n);
            x = residual + b.down.forward(ff);
        }
        self.norm.forward(x)
    }

    /// Mean next-token cross entropy. Inputs and targets have identical shape;
    /// callers shift token IDs explicitly, without an implicit final-token loss.
    pub fn training_loss(&self, ids: Tensor<2, Int>, targets: Tensor<2, Int>) -> Tensor<1> {
        self.training_loss_from(ids, targets, 0)
    }

    /// Cross entropy on targets from `first_target` onward. Prefix hidden
    /// states still receive gradients through attention and recurrence.
    pub fn training_loss_from(
        &self,
        ids: Tensor<2, Int>,
        targets: Tensor<2, Int>,
        first_target: usize,
    ) -> Tensor<1> {
        assert_eq!(ids.dims(), targets.dims());
        let [batch, seq] = ids.dims();
        assert!(first_target < seq);
        let hidden =
            self.training_hidden(ids)
                .slice([0..batch, first_target..seq, 0..self.cfg.hidden]);
        let logits = self.head.forward(hidden);
        let targets = targets.slice([0..batch, first_target..seq]);
        let [batch, seq, vocab] = logits.dims();
        burn::nn::loss::CrossEntropyLossConfig::new()
            .init(&logits.device())
            .forward(
                logits.reshape([batch * seq, vocab]),
                targets.reshape([batch * seq]),
            )
    }

    /// Differentiable log probabilities of the generated response tokens under
    /// the temperature-scaled policy. Prefix/feedback tokens are observations.
    pub fn response_log_probs(
        &self,
        ids: Tensor<2, Int>,
        targets: Tensor<2, Int>,
        first_target: usize,
        temperature: f64,
    ) -> Tensor<1> {
        assert_eq!(ids.dims(), targets.dims());
        let [batch, seq] = ids.dims();
        assert!(first_target < seq && temperature.is_finite() && temperature > 0.0);
        let hidden =
            self.training_hidden(ids)
                .slice([0..batch, first_target..seq, 0..self.cfg.hidden]);
        let logits = self.head.forward(hidden) / temperature;
        let targets = targets
            .slice([0..batch, first_target..seq])
            .unsqueeze_dim::<3>(2);
        activation::log_softmax(logits, 2)
            .gather(2, targets)
            .reshape([batch * (seq - first_target)])
    }

    /// Iterate packed gradients once per physical parameter (tied head excluded).
    pub fn packed_parameters<'a>(&'a self) -> Vec<(String, &'a PackedWeight)> {
        let mut out = vec![(
            "token_embd.weight".into(),
            self.embedding.weight.as_ref().unwrap(),
        )];
        if !self.tied_head {
            out.push(("output.weight".into(), self.head.weight.as_ref().unwrap()));
        }
        for (i, b) in self.layers.iter().enumerate() {
            let mut add = |name: &str, m: &'a PackedLinear| {
                out.push((format!("blk.{i}.{name}.weight"), m.weight.as_ref().unwrap()))
            };
            // Keep lifetimes attached to self, not to the closure's argument.
            for (name, m) in [
                ("ffn_gate", &b.gate),
                ("ffn_up", &b.up),
                ("ffn_down", &b.down),
            ] {
                add(name, m);
            }
            match &b.attention {
                Attention::Full(a) => {
                    for (name, m) in [
                        ("attn_q", &a.qg),
                        ("attn_k", &a.k),
                        ("attn_v", &a.v),
                        ("attn_output", &a.out),
                    ] {
                        add(name, m);
                    }
                }
                Attention::Linear(a) => {
                    for (name, m) in [
                        ("attn_qkv", &a.qkv),
                        ("attn_gate", &a.z),
                        ("ssm_alpha", &a.alpha),
                        ("ssm_beta", &a.beta),
                        ("ssm_out", &a.out),
                    ] {
                        add(name, m);
                    }
                }
            }
        }
        out
    }
}

fn rope(x: Tensor<3>, heads: usize, c: &Qwen35Config) -> Tensor<4> {
    crate::kernel::attention::partial_rotary(x, heads, c.head_dim, c.rotary, 0, 1, c.rope_base)
}

fn full(a: &FullAttention, input: Tensor<3>, c: &Qwen35Config) -> Tensor<3> {
    let [_, seq, _] = input.dims();
    let qg =
        a.qg.forward(input.clone())
            .reshape([1, seq, c.heads, c.head_dim * 2]);
    let q = qg.clone().slice([0..1, 0..seq, 0..c.heads, 0..c.head_dim]);
    let gate = qg
        .slice([0..1, 0..seq, 0..c.heads, c.head_dim..2 * c.head_dim])
        .reshape([1, seq, c.heads * c.head_dim]);
    let q = a.q_norm.forward(q).reshape([1, seq, c.heads * c.head_dim]);
    let k = a
        .k_norm
        .forward(
            a.k.forward(input.clone())
                .reshape([1, seq, c.kv_heads, c.head_dim]),
        )
        .reshape([1, seq, c.kv_heads * c.head_dim]);
    let q = rope(q, c.heads, c).permute([0, 2, 1, 3]).reshape([
        1,
        c.kv_heads,
        c.heads / c.kv_heads,
        seq,
        c.head_dim,
    ]);
    let k = rope(k, c.kv_heads, c)
        .permute([0, 2, 3, 1])
        .reshape([1, c.kv_heads, 1, c.head_dim, seq]);
    let scores = q.matmul(k) / (c.head_dim as f64).sqrt();
    let mask = (0..seq)
        .flat_map(|i| (0..seq).map(move |j| j > i))
        .collect::<Vec<_>>();
    let mask = Tensor::<2, Bool>::from_data(TensorData::new(mask, [seq, seq]), &scores.device())
        .reshape([1, 1, 1, seq, seq]);
    let p = activation::softmax(scores.mask_fill(mask, f32::NEG_INFINITY), 4);
    let v =
        a.v.forward(input)
            .reshape([1, seq, c.kv_heads, c.head_dim])
            .permute([0, 2, 1, 3])
            .reshape([1, c.kv_heads, 1, seq, c.head_dim]);
    let context = p
        .matmul(v)
        .reshape([1, c.heads, seq, c.head_dim])
        .permute([0, 2, 1, 3])
        .reshape([1, seq, c.heads * c.head_dim]);
    a.out.forward(context * activation::sigmoid(gate))
}

fn recurrent(a: &LinearAttention, input: Tensor<3>, c: &Qwen35Config) -> Tensor<3> {
    let [_, seq, _] = input.dims();
    let channels = (2 * c.key_heads + c.value_heads) * c.state_dim;
    let qkv = a.qkv.forward(input.clone());
    let padded = Tensor::cat(
        vec![
            Tensor::zeros([1, c.conv_width - 1, channels], &qkv.device()),
            qkv,
        ],
        1,
    );
    let mut convolved = Tensor::<3>::zeros([1, seq, channels], &padded.device());
    for j in 0..c.conv_width {
        let values = padded.clone().slice([0..1, j..j + seq, 0..channels]);
        let w = a
            .conv
            .clone()
            .slice([0..channels, j..j + 1])
            .reshape([1, 1, channels]);
        convolved = convolved + values * w;
    }
    let qkv = activation::silu(convolved);
    let alpha = a.alpha.forward(input.clone());
    let beta = activation::sigmoid(a.beta.forward(input.clone()));
    let z = activation::silu(a.z.forward(input)).reshape([1, seq, c.value_heads, c.state_dim]);
    // Head expansion, normalization and gates are independent across time.
    // Batch them before the recurrent scan instead of rebuilding each graph
    // operation once per token and layer.
    let heads = |offset: usize| {
        Tensor::cat(
            (0..c.value_heads)
                .map(|h| {
                    let first = (offset + h % c.key_heads) * c.state_dim;
                    qkv.clone()
                        .slice([0..1, 0..seq, first..first + c.state_dim])
                        .reshape([seq, 1, c.state_dim])
                })
                .collect(),
            1,
        )
    };
    let q = heads(0);
    let k = heads(c.key_heads);
    let q = q.clone()
        / q.square()
            .sum_dim(2)
            .clamp_min(c.epsilon * c.epsilon)
            .sqrt();
    let k = k.clone()
        / k.square()
            .sum_dim(2)
            .clamp_min(c.epsilon * c.epsilon)
            .sqrt();
    let start = 2 * c.key_heads * c.state_dim;
    let v = qkv.clone().slice([0..1, 0..seq, start..channels]).reshape([
        seq,
        c.value_heads,
        c.state_dim,
    ]);
    let x = alpha.reshape([seq, c.value_heads]) + a.bias.clone().reshape([1, c.value_heads]);
    let decay = (a.a.clone().reshape([1, c.value_heads]) * activation::softplus(x, 1.0))
        .exp()
        .reshape([seq, c.value_heads, 1, 1]);
    let beta = beta.reshape([seq, c.value_heads, 1, 1]);
    let mut state = Tensor::<3>::zeros([c.value_heads, c.state_dim, c.state_dim], &qkv.device());
    let mut outputs = Vec::with_capacity(seq);
    for t in 0..seq {
        let q = q
            .clone()
            .slice([t..t + 1, 0..c.value_heads, 0..c.state_dim])
            .reshape([c.value_heads, 1, c.state_dim]);
        let k = k
            .clone()
            .slice([t..t + 1, 0..c.value_heads, 0..c.state_dim])
            .reshape([c.value_heads, 1, c.state_dim]);
        let v = v
            .clone()
            .slice([t..t + 1, 0..c.value_heads, 0..c.state_dim])
            .reshape([c.value_heads, c.state_dim, 1]);
        let decay = decay
            .clone()
            .slice([t..t + 1, 0..c.value_heads, 0..1, 0..1])
            .reshape([c.value_heads, 1, 1]);
        let b = beta
            .clone()
            .slice([t..t + 1, 0..c.value_heads, 0..1, 0..1])
            .reshape([c.value_heads, 1, 1]);
        let decayed = state * decay;
        let delta = (v - (decayed.clone() * k.clone()).sum_dim(2)) * b;
        state = decayed + delta * k;
        let out = (state.clone() * q)
            .sum_dim(2)
            .reshape([1, 1, c.value_heads, c.state_dim])
            / (c.state_dim as f64).sqrt();
        outputs.push(out);
    }
    let out = a.norm.forward(Tensor::cat(outputs, 1)) * z;
    a.out
        .forward(out.reshape([1, seq, c.value_heads * c.state_dim]))
}

/// Gradients in native GGUF tensor names. Packed gradients are F32 tensors in
/// [expert, output, input] order; auxiliary gradients preserve flattened GGUF order.
#[derive(Clone, Debug)]
pub struct Qwen35Gradients {
    pub packed: std::collections::BTreeMap<String, Tensor<3>>,
    pub auxiliary: std::collections::BTreeMap<String, Tensor<1>>,
}

impl Qwen35 {
    pub fn gradients(
        &self,
        gradients: &mut burn::tensor::Gradients,
    ) -> anyhow::Result<Qwen35Gradients> {
        let mut packed = std::collections::BTreeMap::new();
        for (name, weight) in self.packed_parameters() {
            let grad = weight
                .grad_remove(gradients)
                .ok_or_else(|| anyhow::anyhow!("missing packed gradient: {name}"))?;
            packed.insert(name, grad);
        }
        let mut auxiliary = std::collections::BTreeMap::new();
        macro_rules! add {
            ($name:expr, $value:expr) => {{
                let name: String = $name;
                let grad = $value
                    .grad_remove(gradients)
                    .ok_or_else(|| anyhow::anyhow!("missing auxiliary gradient: {name}"))?;
                auxiliary.insert(name, grad);
            }};
        }
        add!("output_norm.weight".into(), self.norm.gamma.val());
        for (i, b) in self.layers.iter().enumerate() {
            add!(format!("blk.{i}.attn_norm.weight"), b.norm.gamma.val());
            add!(
                format!("blk.{i}.post_attention_norm.weight"),
                b.post_norm.gamma.val()
            );
            match &b.attention {
                Attention::Full(a) => {
                    add!(format!("blk.{i}.attn_q_norm.weight"), a.q_norm.gamma.val());
                    add!(format!("blk.{i}.attn_k_norm.weight"), a.k_norm.gamma.val());
                }
                Attention::Linear(a) => {
                    add!(format!("blk.{i}.ssm_norm.weight"), a.norm.gamma.val());
                    add!(format!("blk.{i}.ssm_a"), a.a.clone());
                    add!(format!("blk.{i}.ssm_dt.bias"), a.bias.clone());
                    let g = a.conv.grad_remove(gradients).ok_or_else(|| {
                        anyhow::anyhow!("missing convolution gradient at layer {i}")
                    })?;
                    let count = g.dims().iter().product::<usize>();
                    // Insert after the closure's final use in this iteration.
                    auxiliary.insert(format!("blk.{i}.ssm_conv1d.weight"), g.reshape([count]));
                }
            }
        }
        Ok(Qwen35Gradients { packed, auxiliary })
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use burn::tensor::Shape;

    fn norm(size: usize, device: &Device) -> RmsNorm {
        RmsNorm {
            gamma: Param::from_tensor(Tensor::ones([size], device)),
            epsilon: 1e-6,
        }
    }
    fn matrix(rows: usize, cols: usize, device: &Device) -> PackedWeight {
        let raw = (0..rows * cols)
            .flat_map(|i| (((i * 7 % 23) as f32 - 11.0) / 200.0).to_le_bytes())
            .collect::<Vec<_>>();
        PackedWeight::from_gguf(&raw, Shape::new([rows, cols]), 0, device).unwrap()
    }
    fn linear(input: usize, output: usize, device: &Device) -> PackedLinear {
        let mut m = PackedLinear::new(input, output);
        m.load(matrix(output, input, device));
        m
    }
    fn model(device: &Device) -> Qwen35 {
        let c = Qwen35Config {
            hidden: 32,
            vocab: 16,
            layers: 2,
            intermediate: 64,
            heads: 2,
            kv_heads: 1,
            head_dim: 32,
            rotary: 16,
            key_heads: 2,
            value_heads: 4,
            state_dim: 32,
            conv_width: 3,
            full_interval: 2,
            context: 16,
            epsilon: 1e-6,
            rope_base: 10000.0,
            kv_f16: false,
            q8_activations: false,
        };
        let mut embedding = PackedEmbedding::new(16, 32);
        embedding.load(matrix(16, 32, device));
        let mut head = PackedLinear::new(32, 16);
        head.load(embedding.weight.as_ref().unwrap().clone());
        let mut layers = Vec::new();
        for i in 0..2 {
            let attention = if i == 0 {
                Attention::Linear(LinearAttention {
                    qkv: linear(32, 256, device),
                    z: linear(32, 128, device),
                    alpha: linear(32, 4, device),
                    beta: linear(32, 4, device),
                    out: linear(128, 32, device),
                    conv: Tensor::from_data(
                        TensorData::new(vec![0.25f32; 256 * 3], [256, 3]),
                        device,
                    ),
                    a: -Tensor::ones([4], device),
                    bias: Tensor::zeros([4], device),
                    norm: norm(32, device),
                })
            } else {
                Attention::Full(FullAttention {
                    qg: linear(32, 128, device),
                    k: linear(32, 32, device),
                    v: linear(32, 32, device),
                    out: linear(64, 32, device),
                    q_norm: norm(32, device),
                    k_norm: norm(32, device),
                })
            };
            layers.push(Block {
                norm: norm(32, device),
                post_norm: norm(32, device),
                attention,
                gate: linear(32, 64, device),
                up: linear(32, 64, device),
                down: linear(64, 32, device),
            });
        }
        Qwen35 {
            cfg: c,
            embedding,
            layers,
            norm: norm(32, device),
            head,
            tied_head: true,
            trace: None,
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn qwen35_policy_gradient_cuda() {
        let device = Device::cuda(0);
        for advantage in [1.0f64, -1.0] {
            let mut m = model(&device);
            m.enable_training();
            let logp = |m: &Qwen35| {
                m.response_log_probs(
                    Tensor::<2, Int>::from_data([[1i32, 2, 3, 4]], &device),
                    Tensor::<2, Int>::from_data([[2i32, 3, 4, 5]], &device),
                    2,
                    1.0,
                )
                .sum()
            };
            let p = logp(&m);
            let before: f32 = p.clone().into_scalar();
            let nll: f32 = m
                .training_loss_from(
                    Tensor::<2, Int>::from_data([[1i32, 2, 3, 4]], &device),
                    Tensor::<2, Int>::from_data([[2i32, 3, 4, 5]], &device),
                    2,
                )
                .into_scalar();
            assert!(
                (before + 2.0 * nll).abs() < 1e-5,
                "log probability normalization/mask"
            );
            let mut backward = (p * (-advantage)).backward();
            let gradient = m.gradients(&mut backward).unwrap();
            m.sgd_step(gradient, 0.01, 1.0, 42).unwrap();
            let after: f32 = logp(&m).into_scalar();
            assert!(
                (after - before) * advantage as f32 > 0.0,
                "reward sign {advantage}: {before}->{after}"
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn qwen35_validation_view_cuda() {
        let device = Device::cuda(0);
        let mut model = model(&device);
        model.enable_training();
        let loss = |m: &Qwen35| {
            m.training_loss_from(
                Tensor::<2, Int>::from_data([[1i32, 2, 3, 4]], &device),
                Tensor::<2, Int>::from_data([[2i32, 3, 4, 5]], &device),
                2,
            )
        };
        let training_loss = loss(&model);
        let expected: f32 = training_loss.clone().into_scalar();
        let validation = model.validation_view();
        assert!(
            validation
                .packed_parameters()
                .iter()
                .all(|(_, w)| !w.is_trainable())
        );
        let warmup = loss(&validation);
        assert!(!warmup.is_tracked());
        let actual: f32 = warmup.into_scalar();
        assert!((actual - expected).abs() < 1e-5);
        let burn::backend::DispatchDevice::Cube(cube) = device.as_dispatch() else {
            panic!("expected a CUDA-backed device");
        };
        let client = cube.client();
        let bytes_in_use = || {
            client
                .memory_report(cubecl_runtime::memory_management::MemoryScope::Device)
                .usage()
                .in_use_bytes
        };
        device.memory_cleanup();
        let before = bytes_in_use();
        for _ in 0..32 {
            let l = loss(&validation);
            assert!(!l.is_tracked());
            let value: f32 = l.into_scalar();
            assert!((value - expected).abs() < 1e-5);
        }
        device.memory_cleanup();
        let after = bytes_in_use();
        assert!(
            after <= before + 1024 * 1024,
            "validation retained memory: {before} -> {after}"
        );
        assert!(
            model
                .packed_parameters()
                .iter()
                .all(|(_, w)| w.is_trainable())
        );
        let mut backward = training_loss.backward();
        assert_eq!(model.gradients(&mut backward).unwrap().packed.len(), 16);
        println!(
            "32 untracked validation forwards: live memory {before} -> {after}; original backward remains usable"
        );
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn qwen35_batched_scan_matches_cached_cuda() {
        let device = Device::cuda(0);
        let mut model = model(&device);
        let tokens = [1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 1];
        let mut cache = model.new_cache();
        let mut reference = Vec::new();
        for token in tokens {
            reference.extend(
                model
                    .forward_cached(
                        Tensor::<2, Int>::from_data([[token]], &device),
                        &device,
                        &mut cache,
                    )
                    .to_data()
                    .try_to_vec::<f32>()
                    .unwrap(),
            );
        }
        {
            use crate::DecoderModel;

            let mut session = model.decoder_session(device.clone(), tokens.len());
            assert!(session.decode(1).is_err());
            let first = session
                .prefill(&[tokens[0] as u32])
                .unwrap()
                .to_data()
                .try_to_vec::<f32>()
                .unwrap();
            for (position, logits) in std::iter::once(first)
                .chain(
                    tokens[1..]
                        .iter()
                        .map(|&token| session.decode(token as u32).unwrap()),
                )
                .enumerate()
            {
                assert_eq!(logits.len(), model.cfg.vocab);
                let expected = &reference[position * logits.len()..(position + 1) * logits.len()];
                assert!(
                    logits
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| (a - b).abs() < 1e-6)
                );
            }
            assert!(session.prefill(&[1]).is_err());
        }
        model.enable_training();
        let actual = model
            .forward_train(Tensor::<2, Int>::from_data([tokens], &device))
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        let error = actual
            .iter()
            .zip(reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            error < 1e-4,
            "all-position training/inference max error {error}"
        );
        println!("16-position batched recurrence maximum logit error: {error}");
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn qwen35_response_mask_cuda() {
        let device = Device::cuda(0);
        let mut model = model(&device);
        // Isolate the input embedding gradient from the dense output-head path.
        model.tied_head = false;
        model.enable_training();
        let ids = || Tensor::<2, Int>::from_data([[1i32, 2, 3, 4]], &device);
        let masked = model.training_loss_from(
            ids(),
            Tensor::<2, Int>::from_data([[2i32, 3, 4, 5]], &device),
            2,
        );
        let value: f32 = masked.clone().into_scalar();
        let changed_prefix: f32 = model
            .training_loss_from(
                ids(),
                Tensor::<2, Int>::from_data([[9i32, 8, 4, 5]], &device),
                2,
            )
            .into_scalar();
        assert_eq!(
            value.to_bits(),
            changed_prefix.to_bits(),
            "masked prefix labels contributed to loss"
        );
        let full = model
            .forward_train(ids())
            .slice([0..1, 2..4, 0..16])
            .reshape([2, 16]);
        let reference: f32 = burn::nn::loss::CrossEntropyLossConfig::new()
            .init(&device)
            .forward(full, Tensor::<1, Int>::from_data([4i32, 5], &device))
            .into_scalar();
        assert!((value - reference).abs() < 1e-6);
        let mut backward = masked.backward();
        let gradients = model.gradients(&mut backward).unwrap();
        let embedding = gradients.packed["token_embd.weight"]
            .clone()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            embedding[32..64].iter().any(|x| x.abs() > 0.0),
            "prefix embedding lost its gradient"
        );
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn qwen35_training_backward_cuda() {
        let device = Device::cuda(0);
        let mut model = model(&device);
        let ids = || Tensor::<2, Int>::from_data([[1i32, 2, 3, 4]], &device);
        let inference = model
            .forward_cached(ids(), &device, &mut model.new_cache())
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        model.enable_training();
        let logits = model.forward_train(ids());
        let last = logits
            .slice([0..1, 3..4, 0..16])
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        for (a, b) in last.iter().zip(&inference) {
            assert!((a - b).abs() < 1e-4, "training/inference {a} vs {b}");
        }
        let loss = model.training_loss(
            ids(),
            Tensor::<2, Int>::from_data([[2i32, 3, 4, 5]], &device),
        );
        let value: f32 = loss.clone().into_scalar();
        let mut backward = loss.backward();
        let gradients = model.gradients(&mut backward).unwrap();
        assert_eq!(gradients.packed.len(), 16);
        assert_eq!(gradients.auxiliary.len(), 11);
        for (name, g) in &gradients.packed {
            let values = g.clone().to_data().try_to_vec::<f32>().unwrap();
            assert!(values.iter().all(|x| x.is_finite()), "nonfinite {name}");
            assert!(values.iter().any(|x| *x != 0.0), "zero {name}");
        }
        for (name, g) in &gradients.auxiliary {
            let values = g.clone().to_data().try_to_vec::<f32>().unwrap();
            assert!(values.iter().all(|x| x.is_finite()), "nonfinite {name}");
        }
        // Numerical derivative through recurrence/time decay across four tokens.
        let analytic = gradients.auxiliary["blk.0.ssm_a"]
            .clone()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let mut evaluate = |delta: f32| -> f32 {
            let Attention::Linear(a) = &mut model.layers[0].attention else {
                unreachable!()
            };
            a.a = Tensor::from_data([-1.0 + delta, -1.0, -1.0, -1.0], &device)
                .autodiff()
                .require_grad();
            model
                .training_loss(
                    ids(),
                    Tensor::<2, Int>::from_data([[2i32, 3, 4, 5]], &device),
                )
                .into_scalar()
        };
        let h = 0.01f32;
        let numerical = (evaluate(h) - evaluate(-h)) / (2.0 * h);
        assert!(
            (analytic - numerical).abs() < 0.0001 * (1.0 + analytic.abs()),
            "decay analytic {analytic}, finite difference {numerical}"
        );
        println!(
            "Rust Qwen training loss {value}, all gradients present; decay derivative {analytic}, numerical {numerical}"
        );
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn qwen35_sgd_backward_cuda() {
        let device = Device::cuda(0);
        let mut model = model(&device);
        model.enable_training();
        let loss = |m: &Qwen35| {
            m.training_loss(
                Tensor::<2, Int>::from_data([[1i32, 2, 3, 4]], &device),
                Tensor::<2, Int>::from_data([[2i32, 3, 4, 5]], &device),
            )
        };
        let initial: f32 = loss(&model).into_scalar();
        for i in 0..4 {
            let mut backward = loss(&model).backward();
            let gradients = model.gradients(&mut backward).unwrap();
            if i == 0 {
                let original = model
                    .embedding
                    .weight
                    .as_ref()
                    .unwrap()
                    .gguf_bytes()
                    .unwrap();
                let mut bad = gradients.clone();
                let key = bad.auxiliary.keys().next().unwrap().clone();
                let count = bad.auxiliary[&key].dims()[0];
                bad.auxiliary
                    .insert(key, Tensor::full([count], f32::NAN, &device));
                assert!(model.sgd_step(bad, 0.05, 1.0, 42).is_err());
                assert_eq!(
                    model
                        .embedding
                        .weight
                        .as_ref()
                        .unwrap()
                        .gguf_bytes()
                        .unwrap(),
                    original
                );
            }
            let update = model.sgd_step(gradients, 0.05, 1.0, 42 + i).unwrap();
            assert!(update.changed_values > 0);
        }
        let final_loss: f32 = loss(&model).into_scalar();
        assert!(final_loss < initial, "SGD loss {initial} -> {final_loss}");
    }
}
