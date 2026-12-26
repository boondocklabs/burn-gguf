//! Lossless GGUF weight storage and CubeCL projections.
//!
//! Weights stay in their original GGUF byte layout, including per-block scales
//! and IQ indices. Activations default to F32. Q8 activation emulation
//! reconstructs the quantized values before projection.
use crate::error::EngineError;
use crate::kernel::capabilities;
use burn::{
    backend::{
        Dispatch, DispatchDevice, backend_extension,
        ops::FloatTensorOps,
        tensor::{FloatTensor, IntTensor},
    },
    module::Module,
    tensor::{Bytes, DType, Device, FloatDType, Int, IntDType, Shape, Tensor, TensorData},
};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
mod autodiff;
mod descriptor;
pub(crate) use descriptor::WeightDesc;
use descriptor::{Format, format_layout};
mod iq;
mod matrix8;
mod portable;
mod shared_projection;
mod simd32;
#[cfg(feature = "kernel-bench")]
#[doc(hidden)]
pub use portable::kernel_launch;
#[cfg(feature = "vulkan")]
pub(crate) use portable::release_device_tables;
mod typed;
mod update;
mod upload;
#[cfg(feature = "vulkan")]
mod vulkan_q8;
use autodiff::TrainingBackend;

/// Operand precision for the typed packed projection kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum PackedMatmulPrecision {
    /// Float32 activation and weight arithmetic.
    #[default]
    F32,
    /// FP16 tensor-core operands with FP32 accumulation when supported.
    F16,
    /// Block-scaled INT8 tensor cores where supported, with the FP16 path as fallback.
    Q8,
}

impl PackedMatmulPrecision {
    fn uses_tensor_cores(self) -> bool {
        self != Self::F32
    }

    fn common(self, other: Self) -> Self {
        if self == other {
            self
        } else if self.uses_tensor_cores() && other.uses_tensor_cores() {
            Self::F16
        } else {
            Self::F32
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TensorCoreMode {
    #[default]
    Off,
    Prefill,
    QuantizedPrefill,
    Fp8Prefill,
    All,
}

impl TensorCoreMode {
    fn precision(self, tokens: usize) -> PackedMatmulPrecision {
        use PackedMatmulPrecision::{F16, F32, Q8};
        match self {
            Self::Prefill if tokens > 1 => F16,
            Self::QuantizedPrefill | Self::Fp8Prefill if tokens > 1 => Q8,
            Self::All => F16,
            _ => F32,
        }
    }
}

#[derive(Module, Debug)]
pub struct PackedWeight {
    storage: Tensor<1, Int>,
    coordinates: Option<Tensor<3>>,
    prefill_fp8: Option<shared_projection::Fp8Rows>,
    #[module(skip)]
    pub(crate) desc: WeightDesc,
    q8_activations: bool,
    #[module(skip)]
    typed_kernels: bool,
    #[module(skip)]
    tensor_cores: TensorCoreMode,
}

impl PackedWeight {
    pub fn is_q8(&self) -> bool {
        self.desc.format == Format::Q8_0 && self.desc.experts == 1 && self.coordinates.is_none()
    }

    #[cfg(feature = "vulkan")]
    pub fn q8_three(
        input: Tensor<2>,
        q: &Self,
        k: &Self,
        v: &Self,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        assert!(q.is_q8() && k.is_q8() && v.is_q8());
        assert_eq!(input.dims()[1], q.desc.columns);
        assert_eq!(
            (q.desc.columns, k.desc.columns),
            (k.desc.columns, v.desc.columns)
        );
        assert_eq!(input.device(), q.storage.device());
        assert_eq!(input.device(), k.storage.device());
        assert_eq!(input.device(), v.storage.device());
        let (q, k, v) = Dispatch::gguf_q8_three(
            input.cast(FloatDType::F32).into_dispatch(),
            q.storage.clone().into_dispatch(),
            k.storage.clone().into_dispatch(),
            v.storage.clone().into_dispatch(),
            q.desc.rows,
            k.desc.rows,
            v.desc.rows,
            q.desc.columns,
        );
        (
            Tensor::from_dispatch(q),
            Tensor::from_dispatch(k),
            Tensor::from_dispatch(v),
        )
    }

    #[cfg(feature = "vulkan")]
    pub fn q8_swiglu(input: Tensor<2>, gate: &Self, up: &Self) -> Tensor<2> {
        assert!(gate.is_q8() && up.is_q8());
        assert_eq!(
            (gate.desc.rows, gate.desc.columns),
            (up.desc.rows, up.desc.columns)
        );
        assert_eq!(input.dims()[1], gate.desc.columns);
        assert_eq!(input.device(), gate.storage.device());
        assert_eq!(input.device(), up.storage.device());
        Tensor::from_dispatch(Dispatch::gguf_q8_swiglu(
            input.cast(FloatDType::F32).into_dispatch(),
            gate.storage.clone().into_dispatch(),
            up.storage.clone().into_dispatch(),
            gate.desc.rows,
            gate.desc.columns,
        ))
    }

    pub fn from_gguf(
        bytes: &[u8],
        shape: Shape,
        format: u32,
        device: &Device,
    ) -> Result<Self, EngineError> {
        let desc = WeightDesc::new(bytes.len(), &shape, format)?;
        Self::upload(desc, device, || Bytes::from_elems(bytes.to_vec()))
    }

    /// Upload Q4_0 weights with four or sixteen consecutive blocks interleaved. The GPU
    /// allocation has the same byte count as GGUF, and ordinary matmul can
    /// still decode it when the routed kernel is unavailable.
    pub fn from_q4_0_interleaved(
        bytes: &[u8],
        shape: Shape,
        blocks: usize,
        device: &Device,
    ) -> Result<Self, EngineError> {
        fn pack<const BLOCKS: usize>(bytes: &[u8]) -> Bytes {
            let mut packed = vec![0u8; bytes.len()];
            for (source, tile) in bytes
                .chunks_exact(18 * BLOCKS)
                .zip(packed.chunks_exact_mut(18 * BLOCKS))
            {
                let (scales, codes) = tile.split_at_mut(2 * BLOCKS);
                for (scale, block) in scales.chunks_exact_mut(2).zip(source.chunks_exact(18)) {
                    scale.copy_from_slice(&block[..2]);
                }
                for (lane, out) in codes.chunks_exact_mut(BLOCKS).enumerate() {
                    for (code, block) in out.iter_mut().zip(source.chunks_exact(18)) {
                        *code = block[2 + lane];
                    }
                }
            }
            Bytes::from_elems(packed)
        }
        let format = match blocks {
            4 => Format::Q4_0_INTERLEAVED,
            16 => Format::Q4_0_INTERLEAVED_16,
            _ => {
                return Err(EngineError::InvalidTensorShape(
                    "expected 4 or 16 Q4 blocks per tile".into(),
                ));
            }
        };
        let desc = WeightDesc::new(bytes.len(), &shape, format.id())?;
        Self::upload(desc, device, || match blocks {
            4 => pack::<4>(bytes),
            _ => pack::<16>(bytes),
        })
    }

    /// Upload an owned, immutable packed buffer without copying its host bytes.
    pub fn from_gguf_bytes(
        bytes: bytes::Bytes,
        shape: Shape,
        format: u32,
        device: &Device,
    ) -> Result<Self, EngineError> {
        Self::from_shared_gguf_bytes(
            bytes,
            shape,
            format,
            device,
            cubecl_environment::bytes::AllocationProperty::Native,
        )
    }

    /// Upload file-backed bytes, staging the mapping before CUDA reads it.
    pub fn from_gguf_mmap_bytes(
        bytes: bytes::Bytes,
        shape: Shape,
        format: u32,
        device: &Device,
    ) -> Result<Self, EngineError> {
        Self::from_shared_gguf_bytes(
            bytes,
            shape,
            format,
            device,
            cubecl_environment::bytes::AllocationProperty::File,
        )
    }

    /// Upload an owned CUDA page-locked buffer without staging it again.
    ///
    /// # Safety
    /// The entire byte range must stay CUDA-registered and readable until the
    /// last clone of `bytes` drops, including clones held by the upload.
    pub unsafe fn from_gguf_pinned_bytes(
        bytes: bytes::Bytes,
        shape: Shape,
        format: u32,
        device: &Device,
    ) -> Result<Self, EngineError> {
        Self::from_shared_gguf_bytes(
            bytes,
            shape,
            format,
            device,
            cubecl_environment::bytes::AllocationProperty::Pinned,
        )
    }

    fn from_shared_gguf_bytes(
        bytes: bytes::Bytes,
        shape: Shape,
        format: u32,
        device: &Device,
        property: cubecl_environment::bytes::AllocationProperty,
    ) -> Result<Self, EngineError> {
        let desc = WeightDesc::new(bytes.len(), &shape, format)?;
        Self::upload(desc, device, || Bytes::from_shared(bytes, property))
    }

    fn upload(
        desc: WeightDesc,
        device: &Device,
        payload: impl FnOnce() -> Bytes,
    ) -> Result<Self, EngineError> {
        if !capabilities::client(device).is_some_and(|c| {
            capabilities::workgroup(&c, 128, 0)
                && c.features().supports_type(cubecl::ir::UIntKind::U8)
        }) {
            return Err(EngineError::InvalidTensorShape(
                "packed GGUF weights require CubeCL byte storage and 128-thread workgroups".into(),
            ));
        }
        let len = desc.bytes();
        // Model weights live for the whole inference session; keep them out
        // of temporary activation pools and their oversized cached slabs.
        // Specify U8 at creation: the default integer dtype would expand the
        // packed bytes to I32 on the host and upload four times the payload.
        let storage = device.memory_persistent_allocations(
            TensorData::from_bytes(payload(), [len], DType::U8),
            |data| Tensor::<1, Int>::from_data(data, (device, DType::U8)),
        );
        Ok(Self::from_storage(desc, storage))
    }

    fn from_storage(desc: WeightDesc, storage: Tensor<1, Int>) -> Self {
        Self {
            storage,
            coordinates: None,
            prefill_fp8: None,
            desc,
            q8_activations: false,
            typed_kernels: false,
            tensor_cores: TensorCoreMode::Off,
        }
    }

    /// Round each block of 32 activation values to signed 8-bit precision
    /// before the F32 dot product. Embeddings and float weights use the
    /// original activations.
    pub fn with_q8_activations(mut self, enabled: bool) -> Self {
        assert!(
            !(enabled && self.is_trainable()),
            "training requires F32 activations"
        );
        let format = self.desc.format.id();
        self.q8_activations = enabled && !matches!(format, 0 | 1) && !portable::extra_gpu(format);
        if self.q8_activations {
            self.prefill_fp8 = None;
        }
        self
    }

    /// Keep short verification batches on the exact single-token dot product.
    pub(crate) fn use_decode_matvec(&mut self) -> Option<()> {
        let format = self.desc.format.id();
        if !self.typed_kernels
            || self.q8_activations
            || self.tensor_cores.precision(1) != PackedMatmulPrecision::F32
            || !(typed::supports_block_matvec(format) || matches!(format, 0 | 8))
        {
            return None;
        }
        self.tensor_cores = TensorCoreMode::Off;
        self.prefill_fp8 = None;
        Some(())
    }

    pub(crate) fn with_typed_kernels(mut self, tensor_cores: TensorCoreMode) -> Self {
        self.typed_kernels = typed::supports(self.desc.format.id());
        self.tensor_cores = tensor_cores;
        self.prefill_fp8 = shared_projection::prepare_prefill_fp8(&self);
        self
    }

    /// Logical [experts, output features, input features] dimensions.
    pub fn shape(&self) -> [usize; 3] {
        [self.desc.experts, self.desc.rows, self.desc.columns]
    }

    /// Physical weight payload and any cached prefill operands on the GPU.
    pub fn resident_bytes(&self) -> usize {
        self.storage.dims()[0] + self.prefill_fp8.as_ref().map_or(0, |fp8| fp8.bytes())
    }

    /// Whether the device can run packed forward and adjoint kernels.
    pub fn supports_gradients(device: &Device) -> bool {
        capabilities::row_plane(device).is_some()
    }

    /// Enable Burn gradients without allocating a dense master-weight matrix.
    /// The expanded, zero-stride leaf has only one backing F32 value. Its
    /// gradient represents the dequantized F32 weight coordinates (STE).
    /// First-order fixed-expert matmul and embedding gradients require fixed-width CubeCL planes.
    /// This does not make the packed encoding or checkpoint updates differentiable.
    pub fn require_grad(mut self) -> Self {
        self.prefill_fp8 = None;
        assert!(
            Self::supports_gradients(&self.storage.device()),
            "packed GGUF autograd requires fixed-width CubeCL planes"
        );
        assert!(!self.q8_activations, "training requires F32 activations");
        let device = self.storage.device().autodiff();
        self.coordinates = Some(
            Tensor::<3>::zeros([1, 1, 1], &device)
                .expand([self.desc.experts, self.desc.rows, self.desc.columns])
                .detach()
                .require_grad(),
        );
        self
    }

    pub fn grad(&self, gradients: &burn::tensor::Gradients) -> Option<Tensor<3>> {
        self.coordinates.as_ref()?.grad(gradients)
    }

    pub fn is_trainable(&self) -> bool {
        self.coordinates.is_some()
    }

    /// Share packed storage without a parameter gradient leaf.
    pub fn inference_view(&self) -> Self {
        let mut view = self.clone();
        view.coordinates = None;
        view.storage = view.storage.without_autodiff();
        view
    }

    pub fn grad_remove(&self, gradients: &mut burn::tensor::Gradients) -> Option<Tensor<3>> {
        self.coordinates.as_ref()?.grad_remove(gradients)
    }

    /// Compute X * W[expert]^T, for native GGUF W shaped [experts, out, in].
    pub fn matmul(&self, x: Tensor<2>, expert: usize) -> Tensor<2> {
        assert_eq!(x.dims()[1], self.desc.columns);
        assert!(expert < self.desc.experts);
        assert_eq!(
            x.device().without_autodiff(),
            self.storage.device().without_autodiff()
        );
        if self.coordinates.is_some() || x.is_autodiff() {
            assert!(
                !x.is_tracked() || Self::supports_gradients(&x.device()),
                "packed GGUF autograd requires fixed-width CubeCL planes"
            );
            let coordinates = self
                .coordinates
                .clone()
                .unwrap_or_else(|| Tensor::<3>::zeros([1, 1, 1], &x.device()).expand(self.shape()));
            return Tensor::from_dispatch(Dispatch::gguf_train_matmul(
                x.into_dispatch(),
                self.storage.clone().into_dispatch(),
                coordinates.into_dispatch(),
                self.desc.format.id(),
                self.desc.rows,
                self.desc.columns,
                expert,
            ));
        }
        assert!(
            x.dims()[0]
                .checked_mul(self.desc.rows)
                .is_some_and(|n| n <= u32::MAX as usize)
        );
        if expert == 0
            && let Some(rhs) = self.prefill_fp8(x.dims()[0], &x.device())
        {
            let lhs = shared_projection::pack_prefill_fp8(x);
            return shared_projection::project_prefill_fp8(&lhs, rhs);
        }
        if self.typed_kernels && !self.q8_activations && expert == 0 {
            let precision = self.tensor_cores.precision(x.dims()[0]);
            return Tensor::from_dispatch(Dispatch::gguf_typed_matmul(
                x.cast(FloatDType::F32).into_dispatch(),
                self.storage.clone().into_dispatch(),
                self.desc.format.id(),
                self.desc.rows,
                self.desc.columns,
                precision,
            ));
        }
        Tensor::from_dispatch(Dispatch::gguf_matmul(
            x.cast(FloatDType::F32).into_dispatch(),
            self.storage.clone().into_dispatch(),
            self.desc.format.id(),
            self.desc.rows,
            self.desc.columns,
            expert,
            self.q8_activations,
        ))
    }

    /// A host-side size hint for callers that can batch several tokens before
    /// routing. This is determined by the kernel's workspace, not the model.
    pub(crate) fn routed_prefill_limit(&self, selected: usize) -> Option<usize> {
        if !portable::force()
            && simd32::routed_iq::supports(self.desc.format.id())
            && capabilities::client(&self.storage.device())
                .is_some_and(|c| simd32::supported(&c) && simd32::has_matrix(&c))
        {
            return simd32::routed_iq::prefill_limit(self.desc, selected);
        }
        if selected > 0
            && self.typed_kernels
            && self.tensor_cores.precision(2).uses_tensor_cores()
            && !self.q8_activations
            && let DispatchDevice::Cube(device) = self.storage.device().as_dispatch()
        {
            let client = device.client();
            if self.tensor_cores.precision(2) == PackedMatmulPrecision::Q8
                && let Some(limit) = typed::int8_routed_prefill_limit(
                    &client,
                    self.desc.format.id(),
                    self.desc.experts,
                    selected,
                    self.desc.rows,
                    self.desc.columns,
                )
            {
                return Some(limit);
            }
            if !typed::supports_tensor_core(&client) {
                return None;
            }
            // Target two MMA token tiles per active expert on average.
            let routes = self
                .desc
                .experts
                .saturating_mul(2 * crate::kernel::TENSOR_CORE_TOKENS);
            return Some((routes / selected).clamp(32, 256));
        }
        let _ = selected;
        None
    }

    #[cfg(feature = "north-facet")]
    pub(crate) fn counted_vocabulary(
        &self,
        x: Tensor<2>,
        ids: Tensor<1, Int>,
    ) -> Option<Tensor<1>> {
        let [experts, rows, columns] = self.shape();
        let format = self.desc.format.id();
        if experts != 1
            || !typed::supports_block_matvec(format)
            || self.q8_activations
            || self.is_trainable()
            || x.is_tracked()
        {
            return None;
        }
        Some(Tensor::from_dispatch(Dispatch::gguf_counted_head(
            x.cast(FloatDType::F32).into_dispatch(),
            self.storage.clone().into_dispatch(),
            ids.cast(IntDType::I32).into_dispatch(),
            format,
            rows,
            columns,
        )))
    }

    /// Each vocabulary row is a one-row expert. Reuse routed matvec without
    /// gathering, re-packing or dequantizing an intermediate weight matrix.
    #[cfg(feature = "north-facet")]
    pub(crate) fn vocabulary_rows(&self, x: Tensor<2>, ids: Tensor<2, Int>) -> Tensor<2> {
        assert_eq!(self.desc.experts, 1);
        let mut head = self.clone();
        head.desc.experts = self.desc.rows;
        head.desc.rows = 1;
        let dims = ids.dims();
        head.routed_matmul(x, ids, false).reshape(dims)
    }

    /// Batched selected-expert matmul. IDs are [tokens, selected experts].
    pub fn routed_matmul(&self, x: Tensor<2>, ids: Tensor<2, Int>, expanded: bool) -> Tensor<3> {
        assert!(
            !self.is_trainable() && !x.is_tracked(),
            "routed GGUF backward is not implemented"
        );
        let [tokens, selected] = ids.dims();
        assert!(selected > 0 && selected <= self.desc.experts);
        assert_eq!(
            x.dims(),
            [
                tokens * if expanded { selected } else { 1 },
                self.desc.columns
            ]
        );
        assert_eq!(x.device(), self.storage.device());
        assert_eq!(ids.device(), self.storage.device());
        if self.typed_kernels && !self.q8_activations {
            return Tensor::from_dispatch(Dispatch::gguf_typed_routed_matmul(
                x.cast(FloatDType::F32).into_dispatch(),
                self.storage.clone().into_dispatch(),
                ids.cast(IntDType::I32).into_dispatch(),
                self.desc.format.id(),
                self.desc.rows,
                self.desc.columns,
                self.desc.experts,
                expanded,
                self.tensor_cores.precision(tokens),
            ));
        }
        Tensor::from_dispatch(Dispatch::gguf_routed_matmul(
            x.cast(FloatDType::F32).into_dispatch(),
            self.storage.clone().into_dispatch(),
            ids.cast(IntDType::I32).into_dispatch(),
            self.desc.format.id(),
            self.desc.rows,
            self.desc.columns,
            self.desc.experts,
            expanded,
            self.q8_activations,
        ))
    }

    pub fn embedding(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        assert_eq!(self.desc.experts, 1);
        assert_eq!(
            ids.device().without_autodiff(),
            self.storage.device().without_autodiff()
        );
        assert!(
            ids.dims()
                .iter()
                .product::<usize>()
                .checked_mul(self.desc.columns)
                .is_some_and(|n| n <= u32::MAX as usize)
        );
        if let Some(coordinates) = &self.coordinates {
            return Tensor::from_dispatch(Dispatch::gguf_train_embedding(
                ids.cast(IntDType::I32).into_dispatch(),
                self.storage.clone().into_dispatch(),
                coordinates.clone().into_dispatch(),
                self.desc.format.id(),
                self.desc.rows,
                self.desc.columns,
            ));
        }
        if self.typed_kernels {
            return Tensor::from_dispatch(Dispatch::gguf_typed_embedding(
                ids.cast(IntDType::I32).into_dispatch(),
                self.storage.clone().into_dispatch(),
                self.desc.format.id(),
                self.desc.rows,
                self.desc.columns,
            ));
        }
        Tensor::from_dispatch(Dispatch::gguf_embedding(
            ids.cast(IntDType::I32).into_dispatch(),
            self.storage.clone().into_dispatch(),
            self.desc.format.id(),
            self.desc.rows,
            self.desc.columns,
        ))
    }

    fn supports_fused_down(&self, tokens: usize, selected: usize) -> bool {
        let [experts, rows, columns] = self.shape();
        if selected != 8
            || selected > experts
            || !(1..=8).contains(&tokens)
            || rows < 128
            || !rows.is_multiple_of(4)
            || !columns.is_multiple_of(256)
            || !self.typed_kernels
            || self.q8_activations
            || self.is_trainable()
            || self.tensor_cores.precision(tokens) != PackedMatmulPrecision::F32
            || !typed::supports_block_matvec(self.desc.format.id())
        {
            return false;
        }
        let device = self.storage.device();
        crate::target::Target::of(&device) == crate::target::Target::Cuda
            && capabilities::client(&device).is_some_and(|client| {
                capabilities::fixed_plane(&client) == Some(32)
                    && capabilities::workgroup(&client, 64, 32)
            })
    }

    /// Fuse the down projection only where the existing reduction is ordered.
    pub(crate) fn weighted_routed_mlp(
        &self,
        up: &Self,
        down: &Self,
        x: Tensor<2>,
        ids: Tensor<2, Int>,
        weights: Tensor<2>,
        decode: bool,
    ) -> Tensor<2> {
        let [tokens, selected] = ids.dims();
        let [experts, rows, columns] = down.shape();
        assert_eq!(weights.dims(), [tokens, selected]);
        if (decode || tokens == 1)
            && down.supports_fused_down(tokens, selected)
            && weights.dtype() == DType::F32
            && !weights.is_autodiff()
            && !x.is_autodiff()
        {
            assert_eq!(self.desc.rows, columns);
            assert_eq!(x.device(), down.storage.device());
            assert_eq!(x.device(), weights.device());
            let hidden = self.routed_swiglu(up, x, ids.clone());
            return Tensor::from_dispatch(Dispatch::gguf_routed_down(
                hidden.into_dispatch(),
                down.storage.clone().into_dispatch(),
                ids.cast(IntDType::I32).into_dispatch(),
                weights.into_dispatch(),
                down.desc.format.id(),
                rows,
                columns,
                experts,
            ));
        }
        let outputs = self.routed_mlp(up, down, x, ids);
        crate::kernel::combine_expert_outputs(outputs, weights, decode).reshape([tokens, rows])
    }

    pub(crate) fn routed_mlp(
        &self,
        up: &Self,
        down: &Self,
        x: Tensor<2>,
        ids: Tensor<2, Int>,
    ) -> Tensor<3> {
        let [tokens, selected] = ids.dims();
        let precision = self.tensor_cores.precision(tokens);
        if tokens > 1
            && precision.uses_tensor_cores()
            && selected > 0
            && selected <= self.desc.experts
            && [self, up, down].iter().all(|weight| {
                weight.typed_kernels
                    && weight.tensor_cores.precision(tokens) == precision
                    && !weight.q8_activations
                    && !weight.is_trainable()
            })
            && !x.is_tracked()
            && self.shape() == up.shape()
            && self.desc.format == up.desc.format
            && down.desc.experts == self.desc.experts
            && down.desc.columns == self.desc.rows
            && down.desc.rows == self.desc.columns
            && let DispatchDevice::Cube(device) = self.storage.device().as_dispatch()
            && typed::plane_size(&device.client()).is_some()
            && typed::supports_tensor_core(&device.client())
        {
            return Tensor::from_dispatch(Dispatch::gguf_typed_routed_mlp(
                x.cast(FloatDType::F32).into_dispatch(),
                self.storage.clone().into_dispatch(),
                up.storage.clone().into_dispatch(),
                down.storage.clone().into_dispatch(),
                ids.cast(IntDType::I32).into_dispatch(),
                self.desc.format.id(),
                down.desc.format.id(),
                self.desc.rows,
                self.desc.columns,
                self.desc.experts,
                precision,
            ));
        }
        let hidden = self.routed_swiglu(up, x, ids.clone());
        down.routed_matmul(
            hidden.reshape([tokens * selected, self.desc.rows]),
            ids,
            true,
        )
    }

    /// Selected-expert SiLU(gate * x) * (up * x), without intermediate tensors.
    pub fn routed_swiglu(&self, up: &Self, x: Tensor<2>, ids: Tensor<2, Int>) -> Tensor<3> {
        assert!(
            !self.is_trainable() && !up.is_trainable() && !x.is_tracked(),
            "routed GGUF backward is not implemented"
        );
        assert_eq!(self.shape(), up.shape());
        assert_eq!(self.storage.device(), up.storage.device());
        let [tokens, selected] = ids.dims();
        assert!(selected > 0 && selected <= self.desc.experts);
        assert_eq!(x.dims(), [tokens, self.desc.columns]);
        assert_eq!(x.device(), self.storage.device());
        assert_eq!(ids.device(), self.storage.device());
        if self.typed_kernels
            && up.typed_kernels
            && self.desc.format == up.desc.format
            && !self.q8_activations
            && !up.q8_activations
            && let DispatchDevice::Cube(device) = self.storage.device().as_dispatch()
            && typed::plane_size(&device.client()).is_some()
        {
            return Tensor::from_dispatch(Dispatch::gguf_typed_routed_swiglu(
                x.cast(FloatDType::F32).into_dispatch(),
                self.storage.clone().into_dispatch(),
                up.storage.clone().into_dispatch(),
                ids.cast(IntDType::I32).into_dispatch(),
                self.desc.format.id(),
                self.desc.rows,
                self.desc.columns,
                self.desc.experts,
                self.tensor_cores
                    .precision(tokens)
                    .common(up.tensor_cores.precision(tokens)),
            ));
        }
        let fused = if portable::force() {
            tokens == 1
        } else if !self.q8_activations
            && !up.q8_activations
            && simd32::routed_iq::can_fuse(
                self.desc.format.id(),
                up.desc.format.id(),
                self.desc.rows,
                self.desc.experts,
                tokens,
                selected,
            )
            && capabilities::client(&self.storage.device()).is_some_and(|c| simd32::supported(&c))
        {
            true
        } else {
            self.desc.format == up.desc.format && !portable::extra_gpu(self.desc.format.id())
        };
        if !fused {
            return burn::tensor::activation::silu(self.routed_matmul(
                x.clone(),
                ids.clone(),
                false,
            )) * up.routed_matmul(x, ids, false);
        }
        let lhs = x.cast(FloatDType::F32).into_dispatch();
        let gate = self.storage.clone().into_dispatch();
        let up_storage = up.storage.clone().into_dispatch();
        let ids = ids.cast(IntDType::I32).into_dispatch();
        let q8 = self.q8_activations && up.q8_activations;
        Tensor::from_dispatch(if self.desc.format == up.desc.format {
            Dispatch::gguf_routed_swiglu(
                lhs,
                gate,
                up_storage,
                ids,
                self.desc.format.id(),
                self.desc.rows,
                self.desc.columns,
                self.desc.experts,
                q8,
            )
        } else {
            Dispatch::gguf_routed_swiglu_mixed(
                lhs,
                gate,
                up_storage,
                ids,
                self.desc.format.id(),
                up.desc.format.id(),
                self.desc.rows,
                self.desc.columns,
                self.desc.experts,
            )
        })
    }
}

/// Lazy inference projection: loading never allocates random dense weights.
#[derive(Module, Debug)]
pub struct PackedLinear {
    pub weight: Option<PackedWeight>,
    input_size: usize,
    output_size: usize,
}
impl PackedLinear {
    pub fn new(input_size: usize, output_size: usize) -> Self {
        Self {
            weight: None,
            input_size,
            output_size,
        }
    }
    pub fn load(&mut self, weight: PackedWeight) {
        assert_eq!(
            (weight.desc.columns, weight.desc.rows, weight.desc.experts),
            (self.input_size, self.output_size, 1)
        );
        self.weight = Some(weight);
    }
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        assert!(D > 0);
        let mut dims = x.dims();
        assert_eq!(dims[D - 1], self.input_size);
        let rows = dims[..D - 1].iter().product::<usize>();
        dims[D - 1] = self.output_size;
        self.weight
            .as_ref()
            .expect("load GGUF projection before forward")
            .matmul(x.reshape([rows, self.input_size]), 0)
            .reshape(dims)
    }
}

#[derive(Module, Debug)]
pub struct PackedEmbedding {
    pub weight: Option<PackedWeight>,
    vocab: usize,
    hidden: usize,
}
impl PackedEmbedding {
    pub fn new(vocab: usize, hidden: usize) -> Self {
        Self {
            weight: None,
            vocab,
            hidden,
        }
    }
    pub fn load(&mut self, weight: PackedWeight) {
        assert_eq!(
            (weight.desc.rows, weight.desc.columns, weight.desc.experts),
            (self.vocab, self.hidden, 1)
        );
        self.weight = Some(weight);
    }
    pub fn forward(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        self.weight
            .as_ref()
            .expect("load GGUF embeddings before forward")
            .embedding(ids)
    }
}

#[backend_extension(Cube, Fusion)]
pub trait PackedBackend: burn::backend::Backend {
    #[cfg(feature = "vulkan")]
    #[fusion(dtype = lhs, shape = Shape::new([lhs[0], *rows]))]
    fn gguf_q8_swiglu(
        lhs: FloatTensor<Self>,
        gate: IntTensor<Self>,
        up: IntTensor<Self>,
        rows: usize,
        cols: usize,
    ) -> FloatTensor<Self>;

    #[cfg(feature = "vulkan")]
    #[fusion(meta = |lhs,_q,_k,_v,q_rows,k_rows,v_rows,_cols| {
        let mut q = lhs.clone();
        let mut k = lhs.clone();
        let mut v = lhs.clone();
        q.shape = Shape::new([lhs.shape[0], *q_rows]);
        k.shape = Shape::new([lhs.shape[0], *k_rows]);
        v.shape = Shape::new([lhs.shape[0], *v_rows]);
        (q, k, v)
    })]
    fn gguf_q8_three(
        lhs: FloatTensor<Self>,
        q: IntTensor<Self>,
        k: IntTensor<Self>,
        v: IntTensor<Self>,
        q_rows: usize,
        k_rows: usize,
        v_rows: usize,
        cols: usize,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(dtype = lhs, shape = Shape::new([*rows]))]
    fn gguf_counted_head(
        lhs: FloatTensor<Self>,
        packed: IntTensor<Self>,
        ids: IntTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = lhs, shape = Shape::new([lhs[0], *rows]))]
    fn gguf_typed_matmul(
        lhs: FloatTensor<Self>,
        packed: IntTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
        #[fusion(scalar = precision as u8)] precision: PackedMatmulPrecision,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = DType::F32, shape = Shape::new([ids[0], ids[1], *columns]))]
    fn gguf_typed_embedding(
        ids: IntTensor<Self>,
        packed: IntTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = lhs, shape = Shape::new([ids[0], ids[1], *rows]))]
    fn gguf_typed_routed_matmul(
        lhs: FloatTensor<Self>,
        packed: IntTensor<Self>,
        ids: IntTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
        expanded: bool,
        #[fusion(scalar = precision as u8)] precision: PackedMatmulPrecision,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = lhs, shape = Shape::new([ids[0], *rows]))]
    fn gguf_routed_down(
        lhs: FloatTensor<Self>,
        packed: IntTensor<Self>,
        ids: IntTensor<Self>,
        weights: FloatTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = lhs, shape = Shape::new([ids[0], ids[1], *rows]))]
    fn gguf_typed_routed_swiglu(
        lhs: FloatTensor<Self>,
        gate: IntTensor<Self>,
        up: IntTensor<Self>,
        ids: IntTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
        #[fusion(scalar = precision as u8)] precision: PackedMatmulPrecision,
    ) -> FloatTensor<Self>;

    #[fusion(dtype = lhs, shape = Shape::new([ids[0], ids[1], *columns]))]
    fn gguf_typed_routed_mlp(
        lhs: FloatTensor<Self>,
        gate: IntTensor<Self>,
        up: IntTensor<Self>,
        down: IntTensor<Self>,
        ids: IntTensor<Self>,
        format: u32,
        down_format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
        #[fusion(scalar = precision as u8)] precision: PackedMatmulPrecision,
    ) -> FloatTensor<Self>;

    #[fusion(dtype = lhs, shape = Shape::new([lhs[0], *rows]))]
    fn gguf_matmul(
        lhs: FloatTensor<Self>,
        packed: IntTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
        expert: usize,
        q8_activations: bool,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = DType::F32, shape = Shape::new([ids[0], ids[1], *columns]))]
    fn gguf_embedding(
        ids: IntTensor<Self>,
        packed: IntTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = lhs, shape = Shape::new([ids[0],ids[1],*rows]))]
    fn gguf_routed_matmul(
        lhs: FloatTensor<Self>,
        packed: IntTensor<Self>,
        ids: IntTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
        expanded: bool,
        q8_activations: bool,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = lhs, shape = Shape::new([ids[0],ids[1],*rows]))]
    fn gguf_routed_swiglu(
        lhs: FloatTensor<Self>,
        gate: IntTensor<Self>,
        up: IntTensor<Self>,
        ids: IntTensor<Self>,
        format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
        q8_activations: bool,
    ) -> FloatTensor<Self>;
    #[fusion(dtype = lhs, shape = Shape::new([ids[0],ids[1],*rows]))]
    fn gguf_routed_swiglu_mixed(
        lhs: FloatTensor<Self>,
        gate: IntTensor<Self>,
        up: IntTensor<Self>,
        ids: IntTensor<Self>,
        format: u32,
        up_format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
    ) -> FloatTensor<Self>;
}
impl PackedBackend for CubeBackend {
    #[cfg(feature = "vulkan")]
    fn gguf_q8_swiglu(
        lhs: CubeTensor,
        gate: CubeTensor,
        up: CubeTensor,
        rows: usize,
        cols: usize,
    ) -> CubeTensor {
        assert_eq!(lhs.dtype, DType::F32);
        assert_eq!(lhs.meta.shape()[1], cols);
        assert_eq!((gate.dtype, up.dtype), (DType::U8, DType::U8));
        portable::launch_q8_swiglu(lhs, gate, up, rows, cols)
    }

    #[cfg(feature = "vulkan")]
    fn gguf_q8_three(
        lhs: CubeTensor,
        q: CubeTensor,
        k: CubeTensor,
        v: CubeTensor,
        q_rows: usize,
        k_rows: usize,
        v_rows: usize,
        cols: usize,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        assert_eq!(lhs.dtype, DType::F32);
        assert_eq!(lhs.meta.shape()[1], cols);
        for packed in [&q, &k, &v] {
            assert_eq!(packed.dtype, DType::U8);
        }
        portable::launch_q8_three(lhs, q, k, v, q_rows, k_rows, v_rows, cols)
    }

    fn gguf_counted_head(
        lhs: CubeTensor,
        packed: CubeTensor,
        ids: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> CubeTensor {
        typed::launch_counted(
            into_contiguous(lhs),
            into_contiguous(packed),
            into_contiguous(ids),
            format,
            rows,
            columns,
        )
    }

    fn gguf_typed_matmul(
        lhs: CubeTensor,
        packed: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
        precision: PackedMatmulPrecision,
    ) -> CubeTensor {
        launch_matmul(
            lhs,
            packed,
            format,
            rows,
            columns,
            0,
            false,
            PackedOp::TypedProjection {
                precision,
                q8_input: None,
            },
        )
    }
    fn gguf_typed_embedding(
        ids: CubeTensor,
        packed: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> CubeTensor {
        assert_eq!(ids.meta.num_dims(), 2);
        assert_eq!(ids.dtype, DType::I32);
        let shape = Shape::new([ids.meta.shape()[0], ids.meta.shape()[1], columns]);
        launch(
            ids,
            packed,
            format,
            rows,
            columns,
            0,
            shape,
            PackedOp::TypedEmbedding,
            false,
        )
    }
    fn gguf_typed_routed_matmul(
        lhs: CubeTensor,
        packed: CubeTensor,
        ids: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
        expanded: bool,
        precision: PackedMatmulPrecision,
    ) -> CubeTensor {
        launch_routed(
            lhs,
            packed,
            None,
            ids,
            format,
            rows,
            columns,
            experts,
            expanded,
            false,
            Some(typed::RoutedOptions {
                precision,
                ..Default::default()
            }),
        )
    }
    fn gguf_routed_down(
        lhs: CubeTensor,
        packed: CubeTensor,
        ids: CubeTensor,
        weights: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
    ) -> CubeTensor {
        typed::launch_routed_down(
            into_contiguous(lhs),
            into_contiguous(packed),
            into_contiguous(ids),
            into_contiguous(weights),
            format,
            rows,
            columns,
            experts,
        )
    }
    fn gguf_typed_routed_swiglu(
        lhs: CubeTensor,
        gate: CubeTensor,
        up: CubeTensor,
        ids: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
        precision: PackedMatmulPrecision,
    ) -> CubeTensor {
        launch_routed(
            lhs,
            gate,
            Some((up, format)),
            ids,
            format,
            rows,
            columns,
            experts,
            false,
            false,
            Some(typed::RoutedOptions {
                precision,
                ..Default::default()
            }),
        )
    }

    fn gguf_typed_routed_mlp(
        lhs: CubeTensor,
        gate: CubeTensor,
        up: CubeTensor,
        down: CubeTensor,
        ids: CubeTensor,
        format: u32,
        down_format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
        precision: PackedMatmulPrecision,
    ) -> CubeTensor {
        assert_eq!(ids.meta.num_dims(), 2);
        assert_eq!(ids.dtype, DType::I32);
        let ids = into_contiguous(ids);
        lhs.assert_is_on_same_device(&ids);
        let schedule = typed::prepare_routes(&ids, experts, precision);
        let ordered_intermediate = precision == PackedMatmulPrecision::Q8
            && schedule.is_some()
            && typed::can_order_routed_mlp(
                &lhs,
                [&gate, &up, &down],
                &ids,
                [format, down_format],
                rows,
                columns,
            );
        if ordered_intermediate
            && let Some(schedule) = &schedule
            && let Some(output) = typed::try_fused_intermediate(
                &lhs,
                &gate,
                &up,
                &down,
                &ids,
                [format, down_format],
                rows,
                columns,
                experts,
                schedule,
            )
        {
            return output;
        }
        let hidden = launch_routed(
            lhs,
            gate,
            Some((up, format)),
            ids.clone(),
            format,
            rows,
            columns,
            experts,
            false,
            false,
            Some(typed::RoutedOptions {
                precision,
                schedule: schedule.clone(),
                ordered_intermediate,
            }),
        );
        let routes = ids.meta.num_elements();
        let hidden = CubeBackend::float_reshape(hidden, Shape::new([routes, rows]));
        launch_routed(
            hidden,
            down,
            None,
            ids,
            down_format,
            columns,
            rows,
            experts,
            true,
            false,
            Some(typed::RoutedOptions {
                precision,
                schedule,
                ordered_intermediate,
            }),
        )
    }

    fn gguf_matmul(
        lhs: CubeTensor,
        packed: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
        expert: usize,
        q8_activations: bool,
    ) -> CubeTensor {
        launch_matmul(
            lhs,
            packed,
            format,
            rows,
            columns,
            expert,
            q8_activations,
            PackedOp::Projection,
        )
    }
    fn gguf_embedding(
        ids: CubeTensor,
        packed: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
    ) -> CubeTensor {
        assert_eq!(ids.meta.num_dims(), 2);
        let shape = Shape::new([ids.meta.shape()[0], ids.meta.shape()[1], columns]);
        assert_eq!(ids.dtype, DType::I32);
        launch(
            ids,
            packed,
            format,
            rows,
            columns,
            0,
            shape,
            PackedOp::Embedding,
            false,
        )
    }
    fn gguf_routed_matmul(
        lhs: CubeTensor,
        packed: CubeTensor,
        ids: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
        expanded: bool,
        q8_activations: bool,
    ) -> CubeTensor {
        launch_routed(
            lhs,
            packed,
            None,
            ids,
            format,
            rows,
            columns,
            experts,
            expanded,
            q8_activations,
            None,
        )
    }
    fn gguf_routed_swiglu(
        lhs: CubeTensor,
        gate: CubeTensor,
        up: CubeTensor,
        ids: CubeTensor,
        format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
        q8_activations: bool,
    ) -> CubeTensor {
        launch_routed(
            lhs,
            gate,
            Some((up, format)),
            ids,
            format,
            rows,
            columns,
            experts,
            false,
            q8_activations,
            None,
        )
    }
    fn gguf_routed_swiglu_mixed(
        lhs: CubeTensor,
        gate: CubeTensor,
        up: CubeTensor,
        ids: CubeTensor,
        format: u32,
        up_format: u32,
        rows: usize,
        columns: usize,
        experts: usize,
    ) -> CubeTensor {
        launch_routed(
            lhs,
            gate,
            Some((up, up_format)),
            ids,
            format,
            rows,
            columns,
            experts,
            false,
            false,
            None,
        )
    }
}

fn launch_routed(
    lhs: CubeTensor,
    packed: CubeTensor,
    up: Option<(CubeTensor, u32)>,
    ids: CubeTensor,
    format: u32,
    rows: usize,
    columns: usize,
    experts: usize,
    expanded: bool,
    q8_activations: bool,
    typed: Option<typed::RoutedOptions>,
) -> CubeTensor {
    assert_eq!(ids.meta.num_dims(), 2);
    assert_eq!(ids.dtype, DType::I32);
    assert_eq!(lhs.dtype, DType::F32);
    let tokens = ids.meta.shape()[0];
    let selected = ids.meta.shape()[1];
    assert_eq!(
        lhs.meta.shape().as_slice(),
        [tokens * if expanded { selected } else { 1 }, columns]
    );
    let lhs = into_contiguous(lhs);
    let packed = into_contiguous(packed);
    let ids = into_contiguous(ids);
    lhs.assert_is_on_same_device(&packed);
    lhs.assert_is_on_same_device(&ids);
    assert_eq!(packed.dtype, DType::U8);

    let (block, block_bytes) = format_layout(format).unwrap();
    assert!(columns > 0 && columns % block == 0 && selected > 0 && selected <= experts);
    let elements = rows
        .checked_mul(columns)
        .and_then(|n| n.checked_mul(experts))
        .expect("expert size overflow");
    assert_eq!(packed.meta.num_elements(), elements / block * block_bytes);
    let up = up.map(|(up, up_format)| {
        lhs.assert_is_on_same_device(&up);
        assert_eq!(up.dtype, DType::U8);
        let (up_block, up_bytes) = format_layout(up_format).unwrap();
        assert_eq!(columns % up_block, 0);
        assert_eq!(up.meta.num_elements(), elements / up_block * up_bytes);
        (into_contiguous(up), up_format)
    });
    let shape = Shape::new([tokens, selected, rows]);
    assert!(shape.num_elements() <= u32::MAX as usize);
    if !q8_activations
        && typed::supports(format)
        && up
            .as_ref()
            .is_none_or(|(_, up_format)| *up_format == format)
        && let Some(plane) = typed::plane_size(&lhs.client)
    {
        return typed::launch_routed(
            lhs,
            packed,
            up.map(|(up, _)| up),
            ids,
            shape,
            format,
            columns,
            experts,
            expanded,
            plane,
            typed.unwrap_or_default(),
        );
    }

    let simd32 = !q8_activations
        && !portable::force()
        && simd32::supported(&lhs.client)
        && simd32::word_aligned(&packed, 2);
    if simd32
        && let Some((ref other, up_format)) = up
        && simd32::routed_iq::can_fuse(format, up_format, rows, experts, tokens, selected)
        && simd32::word_aligned(other, 2)
    {
        return simd32::routed_iq::launch_swiglu(
            lhs,
            packed,
            other.clone(),
            ids,
            format,
            up_format,
            rows,
            columns,
            experts,
            shape,
        );
    }
    if simd32
        && up.is_none()
        && simd32::routed_iq::supports(format)
        && tokens != 0
        && rows != 0
        && rows <= 4 * 65535
        && ids.meta.num_elements() <= 65535usize * 65535
        && simd32::routed_iq::enabled()
    {
        return simd32::routed_iq::launch(
            lhs, packed, ids, format, rows, columns, experts, selected, expanded, shape,
        );
    }
    let lhs = if q8_activations && !matches!(format, 0 | 1) {
        portable::roundtrip_q8_activations(lhs)
    } else {
        lhs
    };
    portable::launch_routed(
        lhs, packed, up, ids, format, rows, columns, experts, selected, expanded, shape,
    )
}

enum PackedOp {
    Projection,
    TrainingProjection,
    Embedding,
    TypedProjection {
        precision: PackedMatmulPrecision,
        q8_input: Option<CubeTensor>,
    },
    TypedEmbedding,
}

fn launch_matmul(
    lhs: CubeTensor,
    packed: CubeTensor,
    format: u32,
    rows: usize,
    columns: usize,
    expert: usize,
    q8_activations: bool,
    operation: PackedOp,
) -> CubeTensor {
    assert_eq!(lhs.meta.num_dims(), 2);
    assert_eq!(lhs.meta.shape()[1], columns);
    let m = lhs.meta.shape()[0];
    assert_eq!(lhs.dtype, DType::F32);
    launch(
        lhs,
        packed,
        format,
        rows,
        columns,
        expert,
        Shape::new([m, rows]),
        operation,
        q8_activations,
    )
}

fn launch(
    input: CubeTensor,
    packed: CubeTensor,
    format: u32,
    rows: usize,
    columns: usize,
    expert: usize,
    shape: Shape,
    operation: PackedOp,
    q8_activations: bool,
) -> CubeTensor {
    let embedding = matches!(operation, PackedOp::Embedding | PackedOp::TypedEmbedding);
    input.assert_is_on_same_device(&packed);
    assert_eq!(packed.dtype, DType::U8);
    let input = into_contiguous(input);
    let packed = into_contiguous(packed);
    let (block, block_bytes) = format_layout(format).expect("supported GGUF format");
    assert!(rows > 0 && columns > 0 && columns % block == 0);
    let matrix_elements = rows.checked_mul(columns).expect("matrix size overflow");
    let needed = (matrix_elements / block)
        .checked_mul(block_bytes)
        .and_then(|n| n.checked_mul(if embedding { 1 } else { expert.checked_add(1)? }))
        .expect("packed matrix byte count overflow");
    assert!(
        packed.meta.num_elements() >= needed,
        "packed weight buffer is too short"
    );
    let outputs = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .expect("output size overflow");
    assert!(outputs <= u32::MAX as usize);
    let simd32 = matches!(operation, PackedOp::Projection | PackedOp::Embedding)
        && !portable::force()
        && !q8_activations
        && simd32::supported(&input.client)
        && simd32::word_aligned(&packed, if format == 0 { 4 } else { 2 });
    let typed_plane = match &operation {
        PackedOp::Embedding | PackedOp::TypedEmbedding if typed::supports(format) => Some(1),
        PackedOp::TypedProjection { .. } | PackedOp::TrainingProjection
            if typed::supports(format) =>
        {
            typed::plane_size(&input.client)
        }
        PackedOp::Projection
            if typed::supports(format)
                && !q8_activations
                && !(simd32 && simd32::has_matrix(&input.client)) =>
        {
            typed::plane_size(&input.client)
        }
        _ => None,
    };
    if let Some(plane) = typed_plane {
        let (precision, q8_input) = match operation {
            PackedOp::TypedProjection {
                precision,
                q8_input,
            } => (precision, q8_input),
            _ => (PackedMatmulPrecision::F32, None),
        };
        return typed::launch(
            input, packed, shape, format, rows, columns, embedding, expert, plane, precision,
            q8_input,
        );
    }

    if simd32 && format != gguf_rs::GGMLType::Q4_0 as u32 {
        return simd32::launch(
            input, packed, format, rows, columns, expert, shape, embedding,
        );
    }
    let input = if q8_activations && !embedding && !matches!(format, 0 | 1) {
        portable::roundtrip_q8_activations(input)
    } else {
        input
    };
    portable::launch(
        input, packed, format, rows, columns, expert, shape, embedding,
    )
}

#[cfg(all(
    test,
    any(feature = "cuda", all(feature = "metal", target_os = "macos"))
))]
mod tests;
