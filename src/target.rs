//! Runtime target of a Burn device. An unspecified WGPU adapter can use the
//! portable kernels, but cannot assume Metal or Vulkan launch conventions.
use burn::{backend::DispatchDevice, tensor::Device};
use burn_cubecl::CubeDevice;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Target {
    Cuda,
    /// Native CubeCL Metal runs CubeCL kernels without WGPU resources.
    #[cfg(feature = "metal")]
    NativeMetal,
    /// Metal via WGPU, including the specialized WGPU kernels.
    #[cfg(any(feature = "metal", feature = "vulkan"))]
    Metal,
    Vulkan,
    #[cfg(any(feature = "metal", feature = "vulkan"))]
    PortableWgpu,
    Unsupported,
}

impl Target {
    pub(crate) fn of(device: &Device) -> Self {
        match device.clone().without_autodiff().as_dispatch() {
            DispatchDevice::Cube(device) => Self::cube(&device),
            _ => Self::Unsupported,
        }
    }

    pub(crate) fn cube(device: &CubeDevice) -> Self {
        match device {
            CubeDevice::Cuda(_) => Self::Cuda,
            #[cfg(feature = "metal")]
            CubeDevice::Metal(_) => Self::NativeMetal,
            #[cfg(any(feature = "metal", feature = "vulkan"))]
            CubeDevice::Wgpu(device) => {
                use cubecl::wgpu::WgpuBackend;
                match device.backend {
                    WgpuBackend::Metal if cfg!(feature = "metal") => Self::Metal,
                    WgpuBackend::Vulkan if cfg!(feature = "vulkan") => Self::Vulkan,
                    _ => Self::PortableWgpu,
                }
            }
            _ => Self::Unsupported,
        }
    }

    #[cfg(any(feature = "metal", feature = "vulkan"))]
    pub(crate) fn is_wgpu(self) -> bool {
        matches!(self, Self::Metal | Self::Vulkan | Self::PortableWgpu)
    }
}

#[cfg(all(test, any(feature = "metal", feature = "vulkan")))]
mod tests {
    use super::*;
    use cubecl::wgpu::{WgpuBackend, WgpuDevice};

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn native_metal_is_distinct_from_wgpu() {
        let target = Target::of(&Device::metal());
        assert_eq!(target, Target::NativeMetal);
        assert!(!target.is_wgpu());
    }

    #[test]
    fn wgpu_tag_selects_only_compiled_specializations() {
        for (backend, expected) in [
            (WgpuBackend::Auto, Target::PortableWgpu),
            (
                WgpuBackend::Metal,
                if cfg!(feature = "metal") {
                    Target::Metal
                } else {
                    Target::PortableWgpu
                },
            ),
            (
                WgpuBackend::Vulkan,
                if cfg!(feature = "vulkan") {
                    Target::Vulkan
                } else {
                    Target::PortableWgpu
                },
            ),
        ] {
            assert_eq!(
                Target::cube(&CubeDevice::Wgpu(WgpuDevice::default().on(backend))),
                expected
            );
        }
    }
}
