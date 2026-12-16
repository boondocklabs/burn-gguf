use anyhow::{Result, bail};
use burn_gguf::burn::tensor::Device;

pub enum BenchDevice {
    #[cfg(any(
        feature = "cuda",
        all(feature = "metal", target_os = "macos"),
        not(feature = "vulkan")
    ))]
    Burn(Device),
    #[cfg(feature = "vulkan")]
    Vulkan(burn_gguf::vulkan::VulkanRuntime),
}

impl BenchDevice {
    pub fn device(&self) -> &Device {
        match self {
            #[cfg(any(
                feature = "cuda",
                all(feature = "metal", target_os = "macos"),
                not(feature = "vulkan")
            ))]
            Self::Burn(device) => device,
            #[cfg(feature = "vulkan")]
            Self::Vulkan(runtime) => runtime.device(),
        }
    }
}

pub fn device(name: &str) -> Result<BenchDevice> {
    match name {
        #[cfg(feature = "cuda")]
        "cuda" => Ok(BenchDevice::Burn(Device::cuda(0))),
        #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
        "metal" => Ok(BenchDevice::Burn(burn_gguf::metal_upload::loading_device())),
        #[cfg(all(feature = "metal", target_os = "macos", not(target_arch = "aarch64")))]
        "metal" => Ok(BenchDevice::Burn(Device::wgpu_msl(
            burn_gguf::burn::tensor::DeviceKind::DefaultDevice,
        ))),
        #[cfg(feature = "vulkan")]
        "vulkan" => Ok(BenchDevice::Vulkan(burn_gguf::vulkan::VulkanRuntime::new(
            burn_gguf::burn::tensor::DeviceKind::DefaultDevice,
        ))),
        _ => bail!("backend {name:?} is unavailable in this build"),
    }
}
