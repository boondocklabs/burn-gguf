//! Burn autodiff registrations for packed GGUF matrices.
//!
//! A zero-stride float leaf represents the differentiable weight coordinates;
//! its backing allocation is one float, not a dense master-weight matrix.
//! The actual forward values and input adjoints always read packed GGUF bytes.
use super::*;
use burn::backend::{
    Autodiff, TensorMetadata,
    autodiff::{
        NodeId,
        checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    },
};
use burn::tensor::{IndexingUpdateOp, Slice};
use cubecl::{CubeCount, CubeDim};

#[backend_extension(Autodiff, Cube, Fusion)]
pub trait TrainingBackend: burn::backend::Backend {
    #[fusion(dtype = lhs, shape = Shape::new([lhs[0], *rows]))]
    fn gguf_train_matmul(
        lhs: FloatTensor<Self>,
        packed: IntTensor<Self>,
        coordinates: FloatTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
        expert: usize,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = coordinates, shape = Shape::new([ids[0], ids[1], *columns]))]
    fn gguf_train_embedding(
        ids: IntTensor<Self>,
        packed: IntTensor<Self>,
        coordinates: FloatTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = grad, shape = Shape::new([grad[0], *columns]))]
    fn gguf_transpose(
        grad: FloatTensor<Self>,
        packed: IntTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
        expert: usize,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = grad, shape = Shape::new([grad[1], input[1]]))]
    fn gguf_outer(grad: FloatTensor<Self>, input: FloatTensor<Self>) -> FloatTensor<Self>;
}

impl TrainingBackend for CubeBackend {
    fn gguf_outer(grad: CubeTensor, input: CubeTensor) -> CubeTensor {
        weight_gradient(grad, input)
    }
    fn gguf_train_matmul(
        lhs: CubeTensor,
        packed: CubeTensor,
        coordinates: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
        expert: usize,
    ) -> CubeTensor {
        assert_eq!(coordinates.meta.shape().as_slice()[1..], [rows, columns]);
        launch_matmul(
            lhs,
            packed,
            format,
            rows,
            columns,
            expert,
            false,
            PackedOp::TrainingProjection,
        )
    }
    fn gguf_train_embedding(
        ids: CubeTensor,
        packed: CubeTensor,
        coordinates: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> CubeTensor {
        assert_eq!(coordinates.meta.shape().as_slice(), [1, rows, columns]);
        <Self as PackedBackend>::gguf_embedding(ids, packed, format, rows, columns)
    }
    fn gguf_transpose(
        grad: CubeTensor,
        packed: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
        expert: usize,
    ) -> CubeTensor {
        input_adjoint(grad, packed, format, rows, columns, expert)
    }
}

#[derive(Debug)]
struct MatmulBackward;
impl<B: TrainingBackend + PackedBackend> Backward<B, 2> for MatmulBackward {
    type State = (NodeId, IntTensor<B>, u32, usize, usize, usize, Shape);
    fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, cp: &mut Checkpointer) {
        let [input, weight] = ops.parents;
        let (saved, packed, format, rows, columns, expert, shape) = ops.state;
        let dy = grads.consume::<B>(&ops.node);
        if let Some(node) = input {
            let dx = B::gguf_transpose(dy.clone(), packed, format, rows, columns, expert);
            grads.register::<B>(node.id, dx);
        }
        if let Some(node) = weight {
            let x = cp.retrieve_node_output(saved);
            let dw = B::gguf_outer(dy, x);
            let dw = B::float_reshape(dw, Shape::new([1, rows, columns]));
            let dw = if shape[0] == 1 {
                dw
            } else {
                let zeros = B::float_zeros(shape, &dw.device(), FloatDType::F32);
                B::float_slice_assign(
                    zeros,
                    &[
                        Slice::from(expert..expert + 1),
                        Slice::from(0..rows),
                        Slice::from(0..columns),
                    ],
                    dw,
                )
            };
            grads.register::<B>(node.id, dw);
        }
    }
}

#[derive(Debug)]
struct EmbeddingBackward;
impl<B: TrainingBackend + PackedBackend> Backward<B, 1> for EmbeddingBackward {
    type State = (IntTensor<B>, usize, usize);
    fn backward(self, ops: Ops<Self::State, 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        let dy = grads.consume::<B>(&ops.node);
        if let Some(node) = ops.parents[0].clone() {
            let (ids, rows, columns) = ops.state;
            let count = ids.shape().num_elements();
            let ids = B::int_reshape(ids, Shape::new([count]));
            let dy = B::float_reshape(dy, Shape::new([count, columns]));
            let zeros = B::float_zeros(Shape::new([rows, columns]), &dy.device(), FloatDType::F32);
            let dw = B::float_select_assign(zeros, 0, ids, dy, IndexingUpdateOp::Add);
            grads.register::<B>(
                node.id,
                B::float_reshape(dw, Shape::new([1, rows, columns])),
            );
        }
    }
}

impl<B: TrainingBackend + PackedBackend, C: CheckpointStrategy> TrainingBackend for Autodiff<B, C> {
    fn gguf_outer(_: FloatTensor<Self>, _: FloatTensor<Self>) -> FloatTensor<Self> {
        panic!("higher-order packed GGUF gradients are not implemented")
    }
    fn gguf_train_matmul(
        lhs: FloatTensor<Self>,
        packed: IntTensor<Self>,
        coordinates: FloatTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
        expert: usize,
    ) -> FloatTensor<Self> {
        let shape = coordinates.shape();
        match MatmulBackward
            .prepare::<C>([lhs.node(), coordinates.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let saved = prep.checkpoint(&lhs);
                let out = B::gguf_train_matmul(
                    lhs.into_primitive(),
                    packed.clone(),
                    coordinates.into_primitive(),
                    format,
                    rows,
                    columns,
                    expert,
                );
                prep.finish((saved, packed, format, rows, columns, expert, shape), out)
            }
            OpsKind::UnTracked(prep) => prep.finish(B::gguf_train_matmul(
                lhs.into_primitive(),
                packed,
                coordinates.into_primitive(),
                format,
                rows,
                columns,
                expert,
            )),
        }
    }
    fn gguf_train_embedding(
        ids: IntTensor<Self>,
        packed: IntTensor<Self>,
        coordinates: FloatTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> FloatTensor<Self> {
        match EmbeddingBackward
            .prepare::<C>([coordinates.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let out = B::gguf_train_embedding(
                    ids.clone(),
                    packed,
                    coordinates.into_primitive(),
                    format,
                    rows,
                    columns,
                );
                prep.finish((ids, rows, columns), out)
            }
            OpsKind::UnTracked(prep) => prep.finish(B::gguf_train_embedding(
                ids,
                packed,
                coordinates.into_primitive(),
                format,
                rows,
                columns,
            )),
        }
    }
    fn gguf_transpose(
        _: FloatTensor<Self>,
        _: IntTensor<Self>,
        _: u32,
        _: usize,
        _: usize,
        _: usize,
    ) -> FloatTensor<Self> {
        panic!("higher-order packed GGUF gradients are not implemented")
    }
}

fn weight_gradient(grad: CubeTensor, input: CubeTensor) -> CubeTensor {
    grad.assert_is_on_same_device(&input);
    assert_eq!((grad.dtype, input.dtype), (DType::F32, DType::F32));
    let [tokens, rows]: [usize; 2] = grad.meta.shape().as_slice().try_into().unwrap();
    let [tokens_input, columns]: [usize; 2] = input.meta.shape().as_slice().try_into().unwrap();
    assert_eq!(tokens_input, tokens);
    let grad = into_contiguous(grad);
    let input = into_contiguous(input);
    let shape = Shape::new([rows, columns]);
    let elements = shape.num_elements();
    assert!(elements <= u32::MAX as usize);
    let out = CubeTensor::new_contiguous(
        grad.client.clone(),
        grad.device.clone(),
        shape,
        grad.client.empty(elements * 4),
        DType::F32,
    );
    if elements > 0 {
        let blocks = elements.div_ceil(128);
        let x = blocks.min(65535);
        unsafe {
            crate::kernel::gradient::weight_gradient::launch_unchecked(
                &grad.client,
                CubeCount::Static(x as u32, blocks.div_ceil(x) as u32, 1),
                CubeDim::new_1d(128),
                grad.clone().into_tensor_arg(),
                input.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                rows,
                columns,
            );
        }
    }
    out
}

fn input_adjoint(
    grad: CubeTensor,
    packed: CubeTensor,
    format: u32,
    rows: usize,
    columns: usize,
    expert: usize,
) -> CubeTensor {
    grad.assert_is_on_same_device(&packed);
    assert_eq!(grad.dtype, DType::F32);
    assert_eq!(packed.dtype, DType::U8);
    assert_eq!(grad.meta.num_dims(), 2);
    assert_eq!(grad.meta.shape()[1], rows);
    let grad = into_contiguous(grad);
    let packed = into_contiguous(packed);
    let m = grad.meta.shape()[0];
    let (block, bytes) = format_layout(format).expect("supported GGUF format");
    assert!(rows > 0 && columns > 0 && columns.is_multiple_of(block));
    let needed = rows
        .checked_mul(columns)
        .and_then(|elements| (elements / block).checked_mul(bytes))
        .and_then(|bytes| bytes.checked_mul(expert.checked_add(1)?))
        .expect("packed weight byte count overflow");
    assert!(packed.meta.num_elements() >= needed);
    let shape = Shape::new([m, columns]);
    assert!(shape.num_elements() <= u32::MAX as usize);
    if typed::supports(format)
        && grad.client.properties().hardware.max_units_per_cube
            >= crate::kernel::gradient::ADJOINT_THREADS as u32
    {
        return typed::launch_input_adjoint(grad, packed, shape, format, rows, columns, expert);
    }
    portable::launch_input_adjoint(grad, packed, format, rows, columns, expert, shape)
}
