use burn_cubecl::tensor::CubeTensor;

#[derive(Clone, Copy)]
pub(super) enum Q8Operation {
    Projection,
    Qkv,
    SwiGlu,
}

struct PairOptions {
    projection: bool,
    prefill_projection: bool,
    fused: bool,
    prefill_qkv: bool,
}

impl PairOptions {
    fn from_env() -> Self {
        let enabled = |key| std::env::var(key).as_deref() != Ok("0");
        Self {
            projection: enabled("BURN_GGUF_VULKAN_Q8_PAIR"),
            prefill_projection: enabled("BURN_GGUF_VULKAN_Q8_PREFILL_PAIR"),
            fused: enabled("BURN_GGUF_VULKAN_Q8_FUSED_PAIR"),
            prefill_qkv: enabled("BURN_GGUF_VULKAN_Q8_PREFILL_FUSED_PAIR"),
        }
    }
    fn select(
        &self,
        target: crate::target::Target,
        planes: (u32, u32),
        cols: usize,
        op: Q8Operation,
        tokens: usize,
    ) -> bool {
        if target != crate::target::Target::Vulkan || planes != (16, 16) || !cols.is_multiple_of(32)
        {
            return false;
        }
        match op {
            Q8Operation::Projection if tokens < 4 => self.projection,
            Q8Operation::Projection => self.prefill_projection,
            Q8Operation::Qkv if tokens == 1 => self.fused,
            Q8Operation::Qkv => self.prefill_qkv,
            Q8Operation::SwiGlu => tokens == 1 && self.fused,
        }
    }
}

/// One subgroup covers both halves of a Q8_0 block on 16-lane Vulkan.
pub(super) fn use_paired_q8(input: &CubeTensor, cols: usize, op: Q8Operation) -> bool {
    let hw = &input.client.properties().hardware;
    static OPTIONS: std::sync::OnceLock<PairOptions> = std::sync::OnceLock::new();
    OPTIONS.get_or_init(PairOptions::from_env).select(
        crate::target::Target::cube(&input.device),
        (hw.plane_size_min, hw.plane_size_max),
        cols,
        op,
        input.meta.shape()[0],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::Target;

    #[test]
    fn paired_projection_requires_fixed_sixteen_lane_vulkan() {
        let options = PairOptions {
            projection: true,
            prefill_projection: false,
            fused: true,
            prefill_qkv: true,
        };
        let selected =
            |t, planes, tokens| options.select(t, planes, 576, Q8Operation::Projection, tokens);
        assert!(selected(Target::Vulkan, (16, 16), 1));
        assert!(!selected(Target::Metal, (16, 16), 1));
        assert!(!selected(Target::Vulkan, (16, 32), 1));
        assert!(!selected(Target::Vulkan, (32, 32), 1));
        assert!(!selected(Target::Vulkan, (16, 16), 32));
        assert!(options.select(Target::Vulkan, (16, 16), 576, Q8Operation::Qkv, 32));
    }
}
