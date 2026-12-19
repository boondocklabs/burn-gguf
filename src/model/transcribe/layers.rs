#[path = "decode.rs"]
mod decode;
use super::super::dense::rope;
use anyhow::{Result, ensure};
use burn::tensor::{Device, Tensor, TensorData, activation};
pub(super) use decode::decode;
use safetensors::{Dtype, SafeTensors};

use crate::{GgufLoader, PackedWeight};

pub(super) enum Source<'a> {
    Safe(SafeTensors<'a>),
    Gguf(&'a GgufLoader, super::Execution),
}
pub(super) struct Weights<'a>(pub Source<'a>, pub &'a Device);
impl Weights<'_> {
    pub fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = match &self.0 {
            Source::Safe(t) => t.tensor(name)?,
            Source::Gguf(loader, _) => {
                let data = loader.tensor(name)?;
                ensure!(
                    data.shape().as_slice() == shape,
                    "expected {name} with shape {shape:?}"
                );
                return Ok(data.try_to_vec::<f32>()?);
            }
        };
        ensure!(
            t.shape() == shape && t.dtype() == Dtype::BF16,
            "expected BF16 {name} with shape {shape:?}"
        );
        Ok(t.data()
            .chunks_exact(2)
            .map(|x| half::bf16::from_le_bytes([x[0], x[1]]).to_f32())
            .collect())
    }
    pub fn get<const D: usize>(&self, name: &str, shape: [usize; D]) -> Result<Tensor<D>> {
        Ok(Tensor::from_data(
            TensorData::new(self.values(name, &shape)?, shape),
            self.1,
        ))
    }
    pub fn norm(&self, name: &str, size: usize) -> Result<Norm> {
        Ok(Norm {
            weight: self.get(&format!("{name}.weight"), [size])?,
            // Execution::gguf checks plane capabilities before enabling Auto.
            fused: matches!(self.0, Source::Gguf(_, super::Execution::Auto)),
        })
    }
    pub fn linear(&self, name: &str, input: usize, output: usize, bias: bool) -> Result<Linear> {
        let key = format!("{name}.weight");
        let weight = match &self.0 {
            Source::Gguf(loader, mode) => {
                let packed = loader.tensor_gpu(&key, self.1)?;
                let packed = if *mode == super::Execution::Auto {
                    packed.with_typed_kernels(crate::packed::TensorCoreMode::Prefill)
                } else {
                    packed
                };
                ensure!(packed.shape() == [1, output, input], "invalid matrix {key}");
                Matrix::Packed(Box::new(packed))
            }
            Source::Safe(_) => {
                let shape = if name.contains(".pointwise_conv") {
                    vec![output, input, 1]
                } else {
                    vec![output, input]
                };
                Matrix::Dense(Tensor::<2>::from_data(
                    TensorData::new(self.values(&key, &shape)?, [output, input]),
                    self.1,
                ))
            }
        };
        Ok(Linear {
            weight,
            bias: if bias {
                Some(self.get(&format!("{name}.bias"), [output])?)
            } else {
                None
            },
        })
    }
    pub fn ffn(&self, name: &str, size: usize, bias: bool) -> Result<Ffn> {
        Ok(Ffn {
            up: self.linear(&format!("{name}.up_proj"), size, 3 * size, bias)?,
            gate: self.linear(&format!("{name}.gate_proj"), size, 3 * size, bias)?,
            down: self.linear(&format!("{name}.down_proj"), 3 * size, size, bias)?,
        })
    }
    pub fn attention(&self, name: &str, kind: Kind) -> Result<Attention> {
        let encoder = matches!(kind, Kind::Encoder);
        let size = if encoder { 768 } else { 1024 };
        let kv = if matches!(kind, Kind::Decoder) {
            512
        } else {
            size
        };
        let [q, k, v, o] = if encoder {
            ["linear_q", "linear_k", "linear_v", "linear_out"]
        } else {
            ["q_proj", "k_proj", "v_proj", "o_proj"]
        };
        Ok(Attention {
            q: self.linear(&format!("{name}.{q}"), size, size, false)?,
            k: self.linear(&format!("{name}.{k}"), size, kv, false)?,
            v: self.linear(&format!("{name}.{v}"), size, kv, false)?,
            o: self.linear(&format!("{name}.{o}"), size, size, encoder)?,
            q_norm: self.norm(&format!("{name}.q_norm"), size / 8)?,
            k_norm: self.norm(&format!("{name}.k_norm"), size / 8)?,
            dim: size / 8,
        })
    }
}

enum Matrix {
    Dense(Tensor<2>),
    Packed(Box<PackedWeight>),
}
pub(super) struct Linear {
    weight: Matrix,
    bias: Option<Tensor<1>>,
}
impl Linear {
    pub fn packed(&self) -> Option<&PackedWeight> {
        match &self.weight {
            Matrix::Dense(_) => None,
            Matrix::Packed(w) => Some(w),
        }
    }

    pub fn embedding(&self, token: u32, device: &Device) -> Result<Tensor<2>> {
        let row = token as usize;
        Ok(match &self.weight {
            Matrix::Dense(w) => w.clone().slice([row..row + 1, 0..w.dims()[1]]),
            Matrix::Packed(w) => w
                .embedding(super::super::decoder::tokens(&[token], device)?)
                .reshape([1, w.shape()[2]]),
        })
    }
    pub fn apply(&self, x: Tensor<2>) -> Tensor<2> {
        let y = match &self.weight {
            Matrix::Dense(w) => x.matmul(w.clone().transpose()),
            Matrix::Packed(w) => w.matmul(x, 0),
        };
        match &self.bias {
            Some(b) => y + b.clone().unsqueeze::<2>(),
            None => y,
        }
    }
}
pub(super) struct Norm {
    weight: Tensor<1>,
    fused: bool,
}
impl Norm {
    const EPSILON: f32 = 2.44140625e-10;

    fn apply_fused(&self, x: Tensor<2>) -> Tensor<2> {
        let shape = x.dims();
        let width = self.weight.dims()[0];
        crate::model::turnsense_kernels::rms_norm_matrix(
            x.reshape([shape[0] * (shape[1] / width), width]),
            self.weight.clone().unsqueeze(),
            Self::EPSILON,
        )
        .reshape(shape)
    }

    pub fn apply(&self, x: Tensor<2>) -> Tensor<2> {
        if self.fused {
            return self.apply_fused(x);
        }
        let shape = x.dims();
        let n = self.weight.dims()[0];
        let x = x.reshape([shape[0] * (shape[1] / n), n]);
        let scale = (x.clone().square().mean_dim(1) + Self::EPSILON).sqrt();
        (x / scale * self.weight.clone().unsqueeze::<2>()).reshape(shape)
    }
}
pub(super) struct Ffn {
    up: Linear,
    gate: Linear,
    down: Linear,
}
impl Ffn {
    pub fn apply(&self, x: Tensor<2>) -> Tensor<2> {
        self.down
            .apply(activation::silu(self.gate.apply(x.clone())) * self.up.apply(x))
    }
}

pub(super) enum Kind {
    Encoder,
    Decoder,
    Cross,
}
pub(super) type Tables = (Tensor<4>, Tensor<4>);
pub(super) type Kv = (Tensor<3>, Tensor<3>);
pub(super) struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Norm,
    k_norm: Norm,
    dim: usize,
}
impl Attention {
    fn heads(&self, x: Tensor<2>, tables: Option<&Tables>) -> Tensor<3> {
        let [seq, width] = x.dims();
        let heads = width / self.dim;
        let mut y = x.reshape([1, seq, heads, self.dim]);
        if let Some((cos, sin)) = tables {
            y = rope(y, cos.clone(), sin.clone());
        }
        y.reshape([seq, heads, self.dim]).swap_dims(0, 1)
    }
    pub fn keys_values(&self, x: Tensor<2>, tables: Option<&Tables>) -> Kv {
        (
            self.heads(self.k_norm.apply(self.k.apply(x.clone())), tables),
            self.heads(self.v.apply(x), None),
        )
    }
    pub fn apply(&self, x: Tensor<2>, (k, v): &Kv, tables: Option<&Tables>) -> Tensor<2> {
        let shape = x.dims();
        let q = self.heads(self.q_norm.apply(self.q.apply(x)), tables);
        // Decoder self-attention shares one KV head between adjacent queries.
        let expand = |y: &Tensor<3>| {
            let [h, s, d] = y.dims();
            if h == 8 {
                y.clone()
            } else {
                y.clone()
                    .reshape([h, 1, s, d])
                    .expand([h, 2, s, d])
                    .reshape([8, s, d])
            }
        };
        let scores = q.matmul(expand(k).transpose()) / (self.dim as f32).sqrt();
        let context = activation::softmax(scores, 2).matmul(expand(v));
        self.o.apply(context.swap_dims(0, 1).reshape(shape))
    }
}
