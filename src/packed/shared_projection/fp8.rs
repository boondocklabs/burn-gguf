//! Cached FP8 weights and shared activation packing for dense prefill.
use super::super::*;
use burn_cubecl::kernel::copy_contiguous;

#[derive(Module, Debug)]
pub(in crate::packed) struct Fp8Rows {
    codes: Tensor<2, Int>,
    scales: Tensor<2>,
}

impl Fp8Rows {
    pub(in crate::packed) fn bytes(&self) -> usize {
        (self.codes.shape().num_elements() + self.scales.shape().num_elements()) * 4
    }
}

impl PackedWeight {
    pub(in crate::packed) fn prefill_fp8(
        &self,
        tokens: usize,
        device: &Device,
    ) -> Option<&Fp8Rows> {
        self.prefill_fp8.as_ref().filter(|fp8| {
            typed::fp8::supports_batch(tokens)
                && !self.q8_activations
                && !self.is_trainable()
                && fp8.codes.device() == *device
                && supports_prefill(device, self.desc.columns)
                && [self.desc.rows, self.desc.columns]
                    .into_iter()
                    .all(|width| {
                        tokens
                            .checked_mul(width)
                            .is_some_and(|n| u32::try_from(n).is_ok())
                    })
        })
    }
}

fn supports_prefill(device: &Device, columns: usize) -> bool {
    let DispatchDevice::Cube(cube) = device.as_dispatch() else {
        return false;
    };
    typed::fp8::supports(&cube.client(), columns)
}

pub(in crate::packed) fn prepare_prefill_fp8(weight: &PackedWeight) -> Option<Fp8Rows> {
    const MAX_COPY_BYTES: usize = 64 * 1024 * 1024;

    let device = weight.storage.device();
    let desc = weight.desc;
    if !weight.typed_kernels
        || weight.tensor_cores != TensorCoreMode::Fp8Prefill
        || weight.q8_activations
        || weight.is_trainable()
        || desc.experts != 1
        || !(weight.is_q8() || typed::supports_int8(desc.format.id()))
        || desc.rows.saturating_mul(desc.columns) > MAX_COPY_BYTES
        || !supports_prefill(&device, desc.columns)
    {
        return None;
    }
    let (codes, scales) = device.memory_persistent_allocations(weight.storage.clone(), |storage| {
        Dispatch::prepare_prefill_fp8(
            storage.into_dispatch(),
            desc.format.id(),
            desc.rows,
            desc.columns,
        )
    });
    Some(Fp8Rows {
        codes: Tensor::from_dispatch(codes),
        scales: Tensor::from_dispatch(scales),
    })
}

pub(in crate::packed) fn pack_prefill_fp8(input: Tensor<2>) -> Fp8Rows {
    let (codes, scales) = Dispatch::pack_prefill_fp8(input.cast(FloatDType::F32).into_dispatch());
    Fp8Rows {
        codes: Tensor::from_dispatch(codes),
        scales: Tensor::from_dispatch(scales),
    }
}

pub(in crate::packed) fn project_prefill_fp8(lhs: &Fp8Rows, rhs: &Fp8Rows) -> Tensor<2> {
    Tensor::from_dispatch(Dispatch::project_prefill_fp8(
        lhs.codes.clone().into_dispatch(),
        lhs.scales.clone().into_dispatch(),
        rhs.codes.clone().into_dispatch(),
        rhs.scales.clone().into_dispatch(),
    ))
}

pub(super) fn project_prefill_fp8_group(
    lhs: &Fp8Rows,
    first: &Fp8Rows,
    second: &Fp8Rows,
    third: Option<&Fp8Rows>,
) -> [Tensor<2>; 3] {
    let include_third = third.is_some();
    let third = third.unwrap_or(second);
    let (a, b, c) = Dispatch::project_prefill_fp8_group(
        lhs.codes.clone().into_dispatch(),
        lhs.scales.clone().into_dispatch(),
        first.codes.clone().into_dispatch(),
        first.scales.clone().into_dispatch(),
        second.codes.clone().into_dispatch(),
        second.scales.clone().into_dispatch(),
        third.codes.clone().into_dispatch(),
        third.scales.clone().into_dispatch(),
        include_third,
    );
    [a, b, c].map(Tensor::from_dispatch)
}

#[backend_extension(Cube, Fusion)]
trait Fp8PrefillBackend: burn::backend::Backend {
    #[fusion(meta = |packed, _format, rows, columns| {
        let mut codes = packed.clone();
        codes.dtype = DType::U32;
        codes.shape = Shape::new([*rows, *columns / 4]);
        let mut scales = codes.clone();
        scales.dtype = DType::F32;
        scales.shape = Shape::new([*rows, 1]);
        (codes, scales)
    })]
    fn prepare_prefill_fp8(
        packed: IntTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> (IntTensor<Self>, FloatTensor<Self>);

    #[fusion(meta = |lhs| {
        let mut codes = lhs.clone();
        codes.dtype = DType::U32;
        codes.shape[1] /= 4;
        let mut scales = lhs.clone();
        scales.shape[1] = 1;
        (codes, scales)
    })]
    fn pack_prefill_fp8(lhs: FloatTensor<Self>) -> (IntTensor<Self>, FloatTensor<Self>);

    #[fusion(dtype = DType::F32, shape = Shape::new([lhs[0], rhs[0]]))]
    fn project_prefill_fp8(
        lhs: IntTensor<Self>,
        lhs_scales: FloatTensor<Self>,
        rhs: IntTensor<Self>,
        rhs_scales: FloatTensor<Self>,
    ) -> FloatTensor<Self>;

    #[fusion(meta = |lhs, _lhs_scales, first, _first_scales, second, _second_scales, third, _third_scales, _include_third| {
        let output = |rows| {
            let mut value = lhs.clone();
            value.dtype = DType::F32;
            value.shape[1] = rows;
            value
        };
        (output(first.shape[0]), output(second.shape[0]), output(third.shape[0]))
    })]
    fn project_prefill_fp8_group(
        lhs: IntTensor<Self>,
        lhs_scales: FloatTensor<Self>,
        first: IntTensor<Self>,
        first_scales: FloatTensor<Self>,
        second: IntTensor<Self>,
        second_scales: FloatTensor<Self>,
        third: IntTensor<Self>,
        third_scales: FloatTensor<Self>,
        include_third: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

impl Fp8PrefillBackend for CubeBackend {
    fn prepare_prefill_fp8(
        packed: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> (CubeTensor, CubeTensor) {
        typed::fp8::prepare_weights(&packed, format, rows, columns)
    }

    fn pack_prefill_fp8(lhs: CubeTensor) -> (CubeTensor, CubeTensor) {
        let lhs = into_contiguous(lhs);
        let lhs = if lhs
            .handle
            .offset_start
            .unwrap_or_default()
            .is_multiple_of(16)
        {
            lhs
        } else {
            copy_contiguous(lhs)
        };
        typed::fp8::prepare_input(&lhs)
    }

    fn project_prefill_fp8(
        lhs: CubeTensor,
        lhs_scales: CubeTensor,
        rhs: CubeTensor,
        rhs_scales: CubeTensor,
    ) -> CubeTensor {
        typed::fp8::matmul(lhs, lhs_scales, rhs, rhs_scales)
    }

    fn project_prefill_fp8_group(
        lhs: CubeTensor,
        lhs_scales: CubeTensor,
        first: CubeTensor,
        first_scales: CubeTensor,
        second: CubeTensor,
        second_scales: CubeTensor,
        third: CubeTensor,
        third_scales: CubeTensor,
        include_third: bool,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let [a, b, c] = typed::fp8::matmul_group(
            lhs,
            lhs_scales,
            [first, second, third],
            [first_scales, second_scales, third_scales],
            include_third,
        );
        (a, b, c)
    }
}
