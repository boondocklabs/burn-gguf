//! Stochastic SGD in native GGUF Q8_0 blocks. No master-weight matrix.
use super::*;

pub(crate) fn update_bytes(
    raw: &mut [u8],
    grad: &[f32],
    format: u32,
    rate: f64,
    seed: u64,
) -> anyhow::Result<usize> {
    anyhow::ensure!(rate.is_finite() && rate > 0.0, "invalid SGD rate");
    anyhow::ensure!(
        grad.iter().all(|g| g.is_finite()),
        "nonfinite packed gradient"
    );
    let mut rng = seed;
    let mut random = || {
        rng = rng.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
    };
    let mut changed = 0;
    match format {
        0 => {
            anyhow::ensure!(raw.len() == grad.len() * 4, "F32 update shape mismatch");
            for (bytes, &g) in raw.as_chunks_mut::<4>().0.iter_mut().zip(grad) {
                let old = f32::from_le_bytes(*bytes);
                let new = (f64::from(old) - rate * f64::from(g)) as f32;
                anyhow::ensure!(new.is_finite(), "F32 update overflow");
                changed += usize::from(new.to_bits() != old.to_bits());
                bytes.copy_from_slice(&new.to_le_bytes());
            }
        }
        8 => {
            anyhow::ensure!(
                grad.len().is_multiple_of(32) && raw.len() == grad.len() / 32 * 34,
                "Q8 update shape mismatch"
            );
            for (block, gradient) in raw
                .as_chunks_mut::<34>()
                .0
                .iter_mut()
                .zip(grad.as_chunks::<32>().0.iter())
            {
                if gradient.iter().all(|g| *g == 0.0) {
                    continue;
                }
                let original = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
                anyhow::ensure!(original.is_finite(), "nonfinite Q8 scale");
                let sign = if original < 0.0 { -1.0 } else { 1.0 };
                let desired: [f64; 32] = std::array::from_fn(|i| {
                    f64::from(original) * f64::from(block[i + 2] as i8)
                        - rate * f64::from(gradient[i])
                });
                let required = desired
                    .iter()
                    .map(|v| {
                        if v * sign >= 0.0 {
                            v * sign / 127.0
                        } else {
                            -v * sign / 128.0
                        }
                    })
                    .fold(0.0, f64::max);
                anyhow::ensure!(required <= 65504.0, "Q8 scale overflow");
                let mut scale = original;
                if required > f64::from(original.abs()) || original == 0.0 {
                    let required = required.max(f64::from(half::f16::from_bits(1).to_f32()));
                    let mut half = half::f16::from_f64(required);
                    if half.to_f64() < required {
                        half = half::f16::from_bits(half.to_bits() + 1);
                    }
                    scale = half.to_f32() * sign as f32;
                }
                for i in 0..32 {
                    let old = block[i + 2] as i8;
                    let value = if scale == original && original != 0.0 {
                        f64::from(old) - rate * f64::from(gradient[i]) / f64::from(scale)
                    } else {
                        desired[i] / f64::from(scale)
                    };
                    let lower = value.clamp(-128.0, 127.0).floor();
                    let rounded =
                        (lower + f64::from(random() < value - lower)).clamp(-128.0, 127.0) as i8;
                    changed += usize::from(scale * f32::from(rounded) != original * f32::from(old));
                    block[i + 2] = rounded as u8;
                }
                block[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
            }
        }
        _ => anyhow::bail!("SGD writeback currently supports Q8_0/F32, not GGML type {format}"),
    }
    Ok(changed)
}

/// Decode only requested scalar coordinates from the existing CPU update buffer.
fn sampled_values(raw: &[u8], format: u32, indices: &[usize]) -> anyhow::Result<Vec<f32>> {
    indices
        .iter()
        .map(|&index| match format {
            0 => {
                let offset = index
                    .checked_mul(4)
                    .ok_or_else(|| anyhow::anyhow!("sample offset overflow"))?;
                let bytes: [u8; 4] = raw
                    .get(offset..offset + 4)
                    .ok_or_else(|| anyhow::anyhow!("sample outside weights"))?
                    .try_into()?;
                Ok(f32::from_le_bytes(bytes))
            }
            8 => {
                let offset = (index / 32)
                    .checked_mul(34)
                    .ok_or_else(|| anyhow::anyhow!("sample offset overflow"))?;
                let block = raw
                    .get(offset..offset + 34)
                    .ok_or_else(|| anyhow::anyhow!("sample outside Q8 weights"))?;
                Ok(half::f16::from_le_bytes([block[0], block[1]]).to_f32()
                    * block[2 + index % 32] as i8 as f32)
            }
            _ => anyhow::bail!("sampled update requires F32/Q8_0 weights"),
        })
        .collect()
}

impl PackedWeight {
    pub fn ggml_type(&self) -> u32 {
        if self.desc.format == Format::Q6_K_PAIR_ALIGNED {
            return Format::Q6_K.id();
        }
        self.desc.format.id()
    }
    pub fn gguf_bytes(&self) -> anyhow::Result<Vec<u8>> {
        let mut bytes = self.storage.clone().to_data().try_to_vec::<u8>()?;
        if self.desc.format == Format::Q6_K_PAIR_ALIGNED {
            crate::quantized_format::gguf::restore_q6_k_pairs(&mut bytes);
        }
        Ok(bytes)
    }
    /// Native GGUF SGD update, preserving the packed representation.
    pub fn updated_sgd(
        &self,
        gradient: Tensor<3>,
        rate: f64,
        seed: u64,
    ) -> anyhow::Result<(Self, usize)> {
        let (weight, changed, _) = self.updated_sgd_sampled(gradient, rate, seed, &[])?;
        Ok((weight, changed))
    }
    /// Reuses the CPU bytes already required by SGD: no additional GPU readback.
    pub fn updated_sgd_sampled(
        &self,
        gradient: Tensor<3>,
        rate: f64,
        seed: u64,
        indices: &[usize],
    ) -> anyhow::Result<(Self, usize, Vec<f32>)> {
        anyhow::ensure!(
            indices.len() <= 256,
            "weight observation is capped at 256 scalars"
        );
        anyhow::ensure!(
            gradient.dims() == self.shape(),
            "packed gradient shape mismatch"
        );
        let gradient = gradient.to_data().try_to_vec::<f32>()?;
        let mut bytes = self.gguf_bytes()?;
        let format = self.ggml_type();
        let changed = update_bytes(&mut bytes, &gradient, format, rate, seed)?;
        let samples = sampled_values(&bytes, format, indices)?;
        let updated = Self::from_gguf(
            &bytes,
            Shape::new(self.shape()),
            format,
            &self.storage.device(),
        )?;
        Ok((
            if self.is_trainable() {
                updated.require_grad()
            } else {
                updated
            },
            changed,
            samples,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coordinate_samples_decode_f32_and_q8_without_full_decode() {
        let raw: Vec<u8> = [-2_f32, 0., 3.5, 8.]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(sampled_values(&raw, 0, &[3, 0, 2]).unwrap(), [8., -2., 3.5]);
        assert!(sampled_values(&raw, 0, &[4]).is_err());
        let mut q8 = vec![0u8; 68];
        q8[..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        q8[2] = (-4i8) as u8;
        q8[34..36].copy_from_slice(&half::f16::from_f32(2.).to_le_bytes());
        q8[67] = 3;
        assert_eq!(sampled_values(&q8, 8, &[0, 63]).unwrap(), [-2., 6.]);
    }
    #[test]
    fn q8_stochastic_updates_preserve_small_gradients_and_zero_blocks() {
        let count = 4096;
        let mut original = Vec::new();
        for _ in 0..count {
            original.extend_from_slice(&half::f16::ONE.to_le_bytes());
            original.extend([1u8; 32]);
        }
        let mut zero = original.clone();
        update_bytes(&mut zero, &vec![0.0; count * 32], 8, 0.01, 7).unwrap();
        assert_eq!(zero, original);
        let mut first = original.clone();
        let mut second = original;
        let gradient = vec![1.0; count * 32];
        update_bytes(&mut first, &gradient, 8, 0.01, 7).unwrap();
        update_bytes(&mut second, &gradient, 8, 0.01, 7).unwrap();
        assert_eq!(first, second);
        let mean = first
            .as_chunks::<34>()
            .0
            .iter()
            .flat_map(|b| b[2..].iter().map(|x| *x as i8 as f64))
            .sum::<f64>()
            / (count * 32) as f64;
        assert!((mean - 0.99).abs() < 0.001, "mean {mean}");
    }
    #[test]
    fn q8_updates_preserve_scale_sign_and_can_learn_from_zero() {
        let mut raw = vec![0u8; 34];
        raw[..2].copy_from_slice(&half::f16::NEG_ONE.to_le_bytes());
        raw[2..].fill((-128i8) as u8);
        update_bytes(&mut raw, &[-1.0; 32], 8, 0.001, 2).unwrap();
        let scale = half::f16::from_le_bytes([raw[0], raw[1]]).to_f32();
        assert!(scale < -1.0 && scale > -1.01);
        let mut raw = vec![0u8; 34];
        update_bytes(&mut raw, &[1.0; 32], 8, 0.2, 2).unwrap();
        let scale = half::f16::from_le_bytes([raw[0], raw[1]]).to_f32();
        assert!((scale * (raw[2] as i8 as f32) + 0.2).abs() < 0.003);
    }
}
