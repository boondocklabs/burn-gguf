#[cfg(not(target_arch = "wasm32"))]
#[path = "decode.rs"]
mod decode;
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
#[path = "webgraph.rs"]
pub(super) mod webgraph;
use super::super::rope::rope;
use anyhow::{Result, ensure};
use burn::tensor::{Device, Tensor, TensorData, activation};
#[cfg(not(target_arch = "wasm32"))]
pub(super) use decode::decode;
use safetensors::{Dtype, SafeTensors};

use crate::GgufLoader;
#[cfg(not(target_arch = "wasm32"))]
use crate::PackedWeight;

pub(super) enum Source<'a> {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    Safe(SafeTensors<'a>),
    Gguf(&'a GgufLoader, super::Execution),
}
pub(super) struct Weights<'a>(pub Source<'a>, pub &'a Device);
impl Weights<'_> {
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn fused(&self) -> bool {
        // Execution::gguf already checked the device's fixed-plane capabilities.
        matches!(self.0, Source::Gguf(_, super::Execution::Auto))
    }

    pub fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = match &self.0 {
            Source::Safe(t) => t.tensor(name)?,
            Source::Gguf(loader, _) => {
                let data = loader.dense_tensor(name)?;
                ensure!(
                    data.shape().as_slice() == shape,
                    "expected {name} with shape {shape:?}"
                );
                return Ok(data.try_into_vec_as::<f32>()?);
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
            #[cfg(not(target_arch = "wasm32"))]
            fused: self.fused(),
        })
    }
    pub fn linear(&self, name: &str, input: usize, output: usize, bias: bool) -> Result<Linear> {
        let key = format!("{name}.weight");
        let weight = match &self.0 {
            #[cfg(all(feature = "cpu", not(target_arch = "wasm32")))]
            Source::Gguf(_, _)
                if matches!(self.1.as_dispatch(), burn::backend::DispatchDevice::Flex(_)) =>
            {
                Matrix::Dense(self.get(&key, [output, input])?)
            }
            #[cfg(not(target_arch = "wasm32"))]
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
            #[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
            Source::Gguf(loader, _) => {
                if let Some(packed) =
                    super::words::Packed::load(loader, &key, self.1, output, input)?
                {
                    Matrix::Words(packed)
                } else {
                    Matrix::Dense(self.get(&key, [output, input])?)
                }
            }
            _ => {
                let shape = if matches!(self.0, Source::Safe(_))
                    && (name.contains(".pointwise_conv") || name == "aux_ctc.heads.8.net.1")
                {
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
            #[cfg(all(feature = "online", target_arch = "wasm32"))]
            adapter: None,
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
            #[cfg(not(target_arch = "wasm32"))]
            fused: self.fused() && bias,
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

#[cfg_attr(all(feature = "online", target_arch = "wasm32"), derive(Clone))]
enum Matrix {
    #[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
    Words(super::words::Packed),
    Dense(Tensor<2>),
    #[cfg(not(target_arch = "wasm32"))]
    Packed(Box<PackedWeight>),
}
#[cfg_attr(all(feature = "online", target_arch = "wasm32"), derive(Clone))]
pub(super) struct Linear {
    #[cfg(all(feature = "online", target_arch = "wasm32"))]
    adapter: Option<super::online::Rank>,
    weight: Matrix,
    bias: Option<Tensor<1>>,
}
impl Linear {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn packed(&self) -> Option<&PackedWeight> {
        match &self.weight {
            Matrix::Dense(_) => None,
            #[cfg(not(target_arch = "wasm32"))]
            Matrix::Packed(w) => Some(w),
        }
    }

    pub fn embedding(&self, token: u32, device: &Device) -> Result<Tensor<2>> {
        #[cfg(target_arch = "wasm32")]
        let _ = device;
        let row = token as usize;
        Ok(match &self.weight {
            #[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
            Matrix::Words(w) => w.embedding(row)?,
            Matrix::Dense(w) => w.clone().slice([row..row + 1, 0..w.dims()[1]]),
            #[cfg(not(target_arch = "wasm32"))]
            Matrix::Packed(w) => w
                .embedding(super::super::decoder::tokens(&[token], device)?)
                .reshape([1, w.shape()[2]]),
        })
    }
    #[cfg(target_arch = "wasm32")]
    pub fn embeddings(&self, ids: &[u32], device: &Device) -> Result<Tensor<2>> {
        let rows = ids
            .iter()
            .map(|&id| self.embedding(id, device))
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(rows, 0))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn embeddings(&self, ids: &[u32], device: &Device) -> Result<Tensor<2>> {
        let indices = super::super::decoder::tokens(ids, device)?;
        Ok(match &self.weight {
            Matrix::Dense(w) => w.clone().select(0, indices.flatten(0, 1)),
            Matrix::Packed(w) => w.embedding(indices).reshape([ids.len(), w.shape()[2]]),
        })
    }
    fn project(&self, x: Tensor<2>) -> Tensor<2> {
        match &self.weight {
            #[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
            Matrix::Words(w) => w.project(x),
            Matrix::Dense(w) => x.matmul(w.clone().transpose()),
            #[cfg(not(target_arch = "wasm32"))]
            Matrix::Packed(w) => w.matmul(x, 0),
        }
    }
    pub fn apply(&self, x: Tensor<2>) -> Tensor<2> {
        #[cfg(all(feature = "online", target_arch = "wasm32"))]
        let y = match &self.adapter {
            Some(a) => self.project(x.clone()) + a.apply(x),
            None => self.project(x),
        };
        #[cfg(not(all(feature = "online", target_arch = "wasm32")))]
        let y = self.project(x);
        match &self.bias {
            Some(b) => y + b.clone().unsqueeze::<2>(),
            None => y,
        }
    }
}
#[cfg_attr(all(feature = "online", target_arch = "wasm32"), derive(Clone))]
pub(super) struct Norm {
    weight: Tensor<1>,
    #[cfg(not(target_arch = "wasm32"))]
    fused: bool,
}
impl Norm {
    const EPSILON: f32 = 2.44140625e-10;

    pub fn add_normalize(&self, residual: Tensor<2>, update: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        #[cfg(not(target_arch = "wasm32"))]
        if self.fused {
            return self.add_normalize_fused(residual, update);
        }
        let sum = residual + update;
        (sum.clone(), self.apply(sum))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn add_normalize_fused(
        &self,
        residual: Tensor<2>,
        update: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>) {
        crate::model::turnsense_kernels::add_rms_norm_weighted(
            residual,
            update,
            self.weight.clone(),
            Self::EPSILON,
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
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
        #[cfg(not(target_arch = "wasm32"))]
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
#[cfg_attr(all(feature = "online", target_arch = "wasm32"), derive(Clone))]
pub(super) struct Ffn {
    #[cfg(not(target_arch = "wasm32"))]
    fused: bool,
    up: Linear,
    gate: Linear,
    down: Linear,
}
impl Ffn {
    pub fn apply(&self, x: Tensor<2>) -> Tensor<2> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.fused
            && let (Some(g), Some(u)) = (&self.gate.bias, &self.up.bias)
        {
            return self.down.apply(super::encoder_kernels::swiglu(
                self.gate.project(x.clone()),
                self.up.project(x),
                g.clone(),
                u.clone(),
            ));
        }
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
#[cfg_attr(all(feature = "online", target_arch = "wasm32"), derive(Clone))]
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
    fn normalized_heads(&self, x: Tensor<2>, norm: &Norm, tables: Option<&Tables>) -> Tensor<3> {
        #[cfg(not(target_arch = "wasm32"))]
        if norm.fused
            && self.dim == 96
            && let Some((cos, sin)) = tables
        {
            let y = super::rotary::encoder_heads(x, norm.weight.clone(), cos.clone(), sin.clone());
            return self.heads(y, None);
        }
        self.heads(norm.apply(x), tables)
    }

    pub fn keys_values(&self, x: Tensor<2>, tables: Option<&Tables>) -> Kv {
        (
            self.normalized_heads(self.k.apply(x.clone()), &self.k_norm, tables),
            self.heads(self.v.apply(x), None),
        )
    }
    pub fn apply(&self, x: Tensor<2>, kv: &Kv, tables: Option<&Tables>) -> Tensor<2> {
        self.apply_with_mask(x, kv, tables, None)
    }
    pub fn apply_with_mask(
        &self,
        x: Tensor<2>,
        (k, v): &Kv,
        tables: Option<&Tables>,
        mask: Option<&Tensor<3>>,
    ) -> Tensor<2> {
        let shape = x.dims();
        let q = self.normalized_heads(self.q.apply(x), &self.q_norm, tables);
        #[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
        // WebKit on A16 returned zero QK scores for [8, 32, 96] x [8, 96, 32]
        // with the generic matmul. Keep the optimized path on subgroup devices.
        if !q.is_autodiff()
            && let burn::backend::DispatchDevice::Cube(device) = q.device().as_dispatch()
            && !device
                .client()
                .properties()
                .features
                .plane
                .contains(cubecl::ir::features::Plane::Ops)
        {
            let scores = super::words::attention_product(q, k.clone(), true);
            let scores = match mask {
                Some(m) => scores + m.clone(),
                None => scores,
            };
            let weights = activation::softmax(scores / (self.dim as f32).sqrt(), 2);
            let context = super::words::attention_product(weights, v.clone(), false);
            return self.o.apply(context.swap_dims(0, 1).reshape(shape));
        }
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
        let scores = q.matmul(expand(k).transpose());
        let scores = match mask {
            Some(m) => scores + m.clone(),
            None => scores,
        };
        #[cfg(not(target_arch = "wasm32"))]
        let weights = if self.q_norm.fused && self.dim == 96 {
            super::encoder_kernels::softmax(scores)
        } else {
            activation::softmax(scores / (self.dim as f32).sqrt(), 2)
        };
        #[cfg(target_arch = "wasm32")]
        let weights = activation::softmax(scores / (self.dim as f32).sqrt(), 2);
        let context = weights.matmul(expand(v));
        self.o.apply(context.swap_dims(0, 1).reshape(shape))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CubeCL device with fixed-width planes"]
    fn residual_norm_and_swiglu_match_eager() {
        let device = Device::default();
        assert!(super::super::rotary::supported(&device));
        let matrix = |rows: usize, width: usize, seed: usize| {
            let data = (0..rows * width)
                .map(|i| ((i * seed % 191) as f32 - 95.) / 37.)
                .collect::<Vec<_>>();
            Tensor::<2>::from_data(TensorData::new(data, [rows, width]), &device)
        };
        let close = |actual: Tensor<2>, expected: Tensor<2>| {
            assert_eq!(actual.dims(), expected.dims());
            let a = actual.into_data().try_to_vec::<f32>().unwrap();
            let b = expected.into_data().try_to_vec::<f32>().unwrap();
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert!((x - y).abs() < 2e-5, "element {i}: {x} versus {y}");
            }
        };
        // Single-row register path and an encoder tail workgroup.
        for (rows, width) in [(1, 1024), (7, 768)] {
            let residual = matrix(rows, width, 7);
            let update = matrix(rows, width, 13);
            let weight = matrix(1, width, 17);
            let norm = Norm {
                weight: weight.clone().reshape([width]),
                fused: true,
            };
            let expected = residual.clone() + update.clone();
            let (sum, normalized) = norm.add_normalize(residual, update);
            close(sum, expected.clone());
            let rms = (expected.clone().square().mean_dim(1) + Norm::EPSILON).sqrt();
            close(normalized, expected / rms * weight);
        }
        let gate = matrix(1, 3072, 29);
        let up = matrix(1, 3072, 31);
        close(
            crate::model::turnsense_kernels::swiglu(gate.clone(), up.clone()),
            activation::silu(gate) * up,
        );
    }
}

#[cfg(all(feature = "online", target_arch = "wasm32"))]
#[path = "adapter_layers.rs"]
mod adapter_layers;
