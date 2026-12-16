//! Application-owned Vulkan device lifetime.
use burn::tensor::{Device, DeviceKind};
use cubecl::{CubeTuneId, device_handle::DeviceHandle};

/// Owns shutdown of a Vulkan device used by a standalone application.
///
/// Create one owner per device, before loading models. Drop all tensors,
/// sessions and model workers using that device before dropping the owner.
/// Burn and CubeCL share their device services across handles.
pub struct VulkanRuntime {
    device: Option<Device>,
}

impl VulkanRuntime {
    pub fn new(kind: DeviceKind) -> Self {
        Self {
            device: Some(Device::vulkan(kind)),
        }
    }

    pub fn device(&self) -> &Device {
        self.device.as_ref().expect("Vulkan runtime is active")
    }

    /// Finish queued work and join the device runners, reporting cleanup errors.
    pub fn finish(mut self) -> anyhow::Result<()> {
        self.shutdown()
    }

    fn shutdown(&mut self) -> anyhow::Result<()> {
        let Some(device) = self.device.take() else {
            return Ok(());
        };
        let sync = device.sync();
        let burn::backend::DispatchDevice::Cube(cube) = device.as_dispatch() else {
            unreachable!("Vulkan is a CubeCL backend")
        };
        let client = cube.client();
        let gpu = client.service_id().device;
        let fusion = cube.to_id();
        cubecl::tune::release_device_tunables(&CubeTuneId::new(&client, cube));
        crate::packed::release_device_tables(cube);
        drop(client);

        // Fusion and the downstream WGPU service use different device IDs.
        // Join fusion first so its handles are released before the GPU runner exits.
        DeviceHandle::<()>::shutdown(fusion);
        if gpu != fusion {
            DeviceHandle::<()>::shutdown(gpu);
        }
        sync?;
        Ok(())
    }
}

impl Drop for VulkanRuntime {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            tracing::error!(%error, "Vulkan device shutdown failed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PackedWeight;
    use burn::tensor::{Shape, Tensor};
    use std::sync::Arc;

    #[test]
    #[ignore = "requires Vulkan"]
    fn shutdown_releases_tuned_device_and_allows_reopening() -> anyhow::Result<()> {
        for _ in 0..2 {
            let runtime = VulkanRuntime::new(DeviceKind::DefaultDevice);
            let burn::backend::DispatchDevice::Cube(cube) = runtime.device().as_dispatch() else {
                unreachable!()
            };
            let properties = Arc::downgrade(&cube.client().properties_shared());
            {
                let device = runtime.device();
                let mut block = half::f16::ONE.to_le_bytes().to_vec();
                block.extend_from_slice(&[1; 32]);
                let weights = PackedWeight::from_gguf(&block, Shape::new([1, 32]), 8, device)?;
                let ones = Tensor::<2>::ones([32, 32], device);
                let activation = ones.clone().matmul(ones);
                let result = weights
                    .matmul(activation, 0)
                    .try_to_data()?
                    .try_to_vec::<f32>()?;
                assert_eq!(result, vec![1024.; 32]);
            }
            runtime.finish()?;
            assert!(
                properties.upgrade().is_none(),
                "a compute client or server survived device shutdown"
            );
        }
        Ok(())
    }
}
