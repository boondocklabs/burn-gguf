//! Share inference work across packed projections of the same input.
use super::*;
mod fp8;
use fp8::project_prefill_fp8_group;
pub(super) use fp8::{Fp8Rows, pack_prefill_fp8, prepare_prefill_fp8, project_prefill_fp8};

impl PackedWeight {
    pub(crate) fn decode_pair(&self, other: &Self, x: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let [tokens, columns] = x.dims();
        if tokens == 1
            && columns.is_multiple_of(128)
            && x.dtype() == DType::F32
            && !x.is_autodiff()
            && [self, other].iter().all(|w| {
                w.is_q8()
                    && w.typed_kernels
                    && !w.q8_activations
                    && w.desc.columns == columns
                    && w.storage.device() == x.device()
            })
            && crate::target::Target::of(&x.device()) == crate::target::Target::Cuda
            && capabilities::row_plane(&x.device()) == Some(32)
        {
            let (a, b) = Dispatch::project_f32_pair(
                x.into_dispatch(),
                self.storage.clone().into_dispatch(),
                other.storage.clone().into_dispatch(),
                self.desc.format.id(),
                self.desc.rows,
                other.desc.rows,
                columns,
            );
            return (Tensor::from_dispatch(a), Tensor::from_dispatch(b));
        }
        (self.matmul(x.clone(), 0), other.matmul(x, 0))
    }
}

impl PackedLinear {
    pub(crate) fn forward_shared<const D: usize, const N: usize>(
        projections: [&Self; N],
        input: Tensor<D>,
    ) -> [Tensor<D>; N] {
        assert!(D > 0);
        let dims = input.dims();
        let columns = dims[D - 1];
        let tokens = dims[..D - 1].iter().product::<usize>();
        let fallback = |x: Tensor<D>| projections.map(|p| p.forward(x.clone()));
        if N < 2
            || tokens == 0
            || columns == 0
            || !columns.is_multiple_of(256)
            || input.is_autodiff()
        {
            return fallback(input);
        }
        let device = input.device();
        let weights = projections.map(|p| {
            p.weight
                .as_ref()
                .expect("load GGUF projection before forward")
        });
        let eligible = |weight: &PackedWeight| {
            weight.typed_kernels
                && !weight.q8_activations
                && !weight.is_trainable()
                && weight.desc.columns == columns
                && weight.desc.rows > 0
                && weight.storage.device() == device
                && weight.tensor_cores.precision(tokens) == PackedMatmulPrecision::F32
                && typed::supports_block_matvec(weight.desc.format.id())
                && weight.desc.bytes().is_multiple_of(4)
        };
        // A single grid can cover all three projections even when the
        // value layout differs. Leave tensor-core prefill unchanged.
        if let [q, k, v] = weights.as_slice()
            && tokens <= 8
            && q.desc.format.id() == 12
            && k.desc.format == q.desc.format
            && k.desc.rows == v.desc.rows
            && weights.iter().all(|w| eligible(w))
            && crate::target::Target::of(&device) == crate::target::Target::Cuda
            && capabilities::client(&device).is_some_and(|c| typed::plane_size(&c) == Some(32))
        {
            let (q, k, v) = Dispatch::project_f32_qkv(
                input
                    .reshape([tokens, columns])
                    .cast(FloatDType::F32)
                    .into_dispatch(),
                q.storage.clone().into_dispatch(),
                k.storage.clone().into_dispatch(),
                v.storage.clone().into_dispatch(),
                v.desc.format.id(),
                q.desc.rows,
                k.desc.rows,
            );
            let mut results = [q, k, v].into_iter();
            return std::array::from_fn(|i| {
                let mut shape = dims;
                shape[D - 1] = weights[i].desc.rows;
                Tensor::<2>::from_dispatch(results.next().unwrap()).reshape(shape)
            });
        }
        if tokens == 1 {
            let DispatchDevice::Cube(cube) = device.as_dispatch() else {
                return fallback(input);
            };
            if typed::plane_size(&cube.client()) != Some(32) {
                return fallback(input);
            }
            for right in (1..N).rev() {
                let b = weights[right];
                if !eligible(b) {
                    continue;
                }
                let Some(left) = (0..right)
                    .rev()
                    .find(|&i| weights[i].desc.format == b.desc.format && eligible(weights[i]))
                else {
                    continue;
                };
                let a = weights[left];
                let lhs = input.clone().reshape([1, columns]).cast(FloatDType::F32);
                let (a, b) = Dispatch::project_f32_pair(
                    lhs.into_dispatch(),
                    a.storage.clone().into_dispatch(),
                    b.storage.clone().into_dispatch(),
                    a.desc.format.id(),
                    a.desc.rows,
                    b.desc.rows,
                    columns,
                );
                let mut paired = std::array::from_fn::<_, N, _>(|_| None);
                paired[left] = Some(a);
                paired[right] = Some(b);
                return std::array::from_fn(|i| {
                    if let Some(projected) = paired[i].take() {
                        let mut shape = dims;
                        shape[D - 1] = weights[i].desc.rows;
                        Tensor::<2>::from_dispatch(projected).reshape(shape)
                    } else {
                        projections[i].forward(input.clone())
                    }
                });
            }
            return fallback(input);
        }
        let fp8 = weights.map(|weight| {
            (weight.desc.columns == columns)
                .then(|| weight.prefill_fp8(tokens, &device))
                .flatten()
        });
        let fp8_count = fp8.iter().flatten().count();
        if fp8_count >= 2 {
            let lhs = pack_prefill_fp8(input.clone().reshape([tokens, columns]));
            if fp8_count == N && matches!(N, 2 | 3) {
                let first = fp8[0].expect("first FP8 projection");
                let second = fp8[1].expect("second FP8 projection");
                let third = fp8.get(2).copied().flatten();
                let mut outputs = project_prefill_fp8_group(&lhs, first, second, third).map(Some);
                return std::array::from_fn(|i| {
                    let mut shape = dims;
                    shape[D - 1] = weights[i].desc.rows;
                    outputs[i]
                        .take()
                        .expect("grouped FP8 result")
                        .reshape(shape)
                });
            }
            return std::array::from_fn(|i| {
                if let Some(rhs) = fp8[i] {
                    let mut shape = dims;
                    shape[D - 1] = weights[i].desc.rows;
                    return project_prefill_fp8(&lhs, rhs).reshape(shape);
                }
                projections[i].forward(input.clone())
            });
        }
        if fp8_count == 1 {
            return fallback(input);
        }
        let padded = typed::pad_activations(tokens);
        let compatible = |w: &&PackedWeight| {
            w.typed_kernels
                && !w.q8_activations
                && !w.is_trainable()
                && w.desc.columns == columns
                && w.storage.device() == device
                && w.tensor_cores.precision(tokens) == PackedMatmulPrecision::Q8
        };
        if !weights.iter().all(compatible)
            || weights
                .iter()
                .filter(|w| {
                    typed::supports_int8(w.desc.format.id()) && w.desc.bytes().is_multiple_of(4)
                })
                .count()
                < 2
        {
            return fallback(input);
        }
        let DispatchDevice::Cube(device) = device.as_dispatch() else {
            return fallback(input);
        };
        let client = device.client();
        if typed::plane_size(&client) != Some(32) || !crate::kernel::int8_matmul::supports(&client)
        {
            return fallback(input);
        }
        let Some(words) = typed::activation_words(tokens, columns, padded) else {
            return fallback(input);
        };
        let lhs = input
            .reshape([tokens, columns])
            .cast(FloatDType::F32)
            .into_dispatch();
        let q8_input = Dispatch::pack_projection_input(lhs.clone(), words, padded);
        weights.map(|weight| {
            let mut shape = dims;
            shape[D - 1] = weight.desc.rows;
            Tensor::<2>::from_dispatch(Dispatch::project_with_q8_input(
                lhs.clone(),
                weight.storage.clone().into_dispatch(),
                q8_input.clone(),
                weight.desc.format.id(),
                weight.desc.rows,
                columns,
            ))
            .reshape(shape)
        })
    }
}

#[backend_extension(Cube, Fusion)]
trait SharedProjectionBackend: burn::backend::Backend {
    #[fusion(meta = |lhs, _q, _k, _v, _v_format, q_rows, kv_rows| {
        let mut q = lhs.clone();
        let mut kv = lhs.clone();
        q.shape[1] = *q_rows;
        kv.shape[1] = *kv_rows;
        (q, kv.clone(), kv)
    })]
    fn project_f32_qkv(
        lhs: FloatTensor<Self>,
        q: IntTensor<Self>,
        k: IntTensor<Self>,
        v: IntTensor<Self>,
        v_format: u32,
        q_rows: usize,
        kv_rows: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = |lhs, _left, _right, _format, left_rows, right_rows, _columns| {
        let mut left = lhs.clone();
        let mut right = lhs.clone();
        left.shape[1] = *left_rows;
        right.shape[1] = *right_rows;
        (left, right)
    })]
    fn project_f32_pair(
        lhs: FloatTensor<Self>,
        left: IntTensor<Self>,
        right: IntTensor<Self>,
        format: u32,
        left_rows: usize,
        right_rows: usize,
        columns: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(dtype = DType::U32, shape = Shape::new([*words]))]
    fn pack_projection_input(lhs: FloatTensor<Self>, words: usize, padded: bool)
    -> IntTensor<Self>;

    #[fusion(dtype = lhs, shape = Shape::new([lhs[0], *rows]))]
    fn project_with_q8_input(
        lhs: FloatTensor<Self>,
        weights: IntTensor<Self>,
        q8_input: IntTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> FloatTensor<Self>;
}

impl SharedProjectionBackend for CubeBackend {
    fn project_f32_qkv(
        lhs: CubeTensor,
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        v_format: u32,
        q_rows: usize,
        kv_rows: usize,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let lhs = into_contiguous(lhs);
        let tokens = lhs.meta.shape()[0];
        let output = |rows| {
            CubeTensor::new_contiguous(
                lhs.client.clone(),
                lhs.device.clone(),
                Shape::new([tokens, rows]),
                lhs.client.empty(tokens * rows * size_of::<f32>()),
                DType::F32,
            )
        };
        let outputs = [output(q_rows), output(kv_rows), output(kv_rows)];
        if typed::launch_qkv(&lhs, [&q, &k, &v], outputs.each_ref(), v_format) {
            return outputs.into();
        }
        let project = |weight, format, rows| {
            launch_matmul(
                lhs.clone(),
                weight,
                format,
                rows,
                lhs.meta.shape()[1],
                0,
                false,
                PackedOp::TypedProjection {
                    precision: PackedMatmulPrecision::F32,
                    q8_input: None,
                },
            )
        };
        (
            project(q, 12, q_rows),
            project(k, 12, kv_rows),
            project(v, v_format, kv_rows),
        )
    }

    fn project_f32_pair(
        lhs: CubeTensor,
        left: CubeTensor,
        right: CubeTensor,
        format: u32,
        left_rows: usize,
        right_rows: usize,
        columns: usize,
    ) -> (CubeTensor, CubeTensor) {
        let lhs = into_contiguous(lhs);
        let output = |rows| {
            CubeTensor::new_contiguous(
                lhs.client.clone(),
                lhs.device.clone(),
                Shape::new([1, rows]),
                lhs.client.empty(rows * size_of::<f32>()),
                DType::F32,
            )
        };
        let a = output(left_rows);
        let b = output(right_rows);
        if typed::launch_pair(&lhs, [&left, &right], [&a, &b], columns, format) {
            return (a, b);
        }
        let project = |weight, rows| {
            launch_matmul(
                lhs.clone(),
                weight,
                format,
                rows,
                columns,
                0,
                false,
                PackedOp::TypedProjection {
                    precision: PackedMatmulPrecision::F32,
                    q8_input: None,
                },
            )
        };
        (project(left, left_rows), project(right, right_rows))
    }

    fn pack_projection_input(lhs: CubeTensor, words: usize, padded: bool) -> CubeTensor {
        let packed = typed::prepare_activations(&into_contiguous(lhs), padded)
            .expect("validated Q8 activation size");
        assert_eq!(packed.meta.num_elements(), words);
        packed
    }

    fn project_with_q8_input(
        lhs: CubeTensor,
        weights: CubeTensor,
        q8_input: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> CubeTensor {
        lhs.assert_is_on_same_device(&q8_input);
        assert_eq!(q8_input.dtype, DType::U32);
        let tokens = lhs.meta.shape()[0];
        assert_eq!(
            typed::activation_words(tokens, columns, typed::pad_activations(tokens)),
            Some(q8_input.meta.num_elements())
        );
        launch_matmul(
            lhs,
            weights,
            format,
            rows,
            columns,
            0,
            false,
            PackedOp::TypedProjection {
                precision: PackedMatmulPrecision::Q8,
                q8_input: Some(q8_input),
            },
        )
    }
}
