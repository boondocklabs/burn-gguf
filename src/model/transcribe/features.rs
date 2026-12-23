use anyhow::{Result, ensure};
use rustfft::{FftPlanner, num_complex::Complex32};

pub(super) struct Features {
    pub window: Vec<f32>,
    pub filters: Vec<f32>,
}

impl Features {
    /// Centered STFT with zero padding. Use the checkpoint's Hann window and
    /// Slaney filters and omit random dither as in NeMo inference.
    pub fn extract(&self, audio: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            (320..=35 * 16000).contains(&audio.len()),
            "expected 20 ms to 35 seconds of 16 kHz mono audio"
        );
        ensure!(
            audio.iter().all(|x| x.is_finite() && x.abs() <= 1.),
            "expected normalized PCM in [-1, 1]"
        );
        let frames = audio.len() / 160;
        let mut mel = self.log_mel(audio, frames, 200);
        Self::normalize(&mut mel, frames);
        Ok(mel)
    }

    pub(super) fn log_mel(&self, audio: &[f32], frames: usize, left: isize) -> Vec<f32> {
        let fft = FftPlanner::new().plan_fft_forward(512);
        let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
        // Only a few Fourier bins contribute to each triangular filter.
        let filters: Vec<Vec<_>> = self
            .filters
            .chunks_exact(257)
            .map(|row| {
                row.iter()
                    .copied()
                    .enumerate()
                    .filter(|(_, w)| *w != 0.)
                    .collect()
            })
            .collect();
        let mut mel = Vec::with_capacity(frames * 128);
        for t in 0..frames {
            let mut buf = [Complex32::default(); 512];
            for (i, w) in self.window.iter().enumerate() {
                let Some(j) = (160 * t + i).checked_add_signed(-left) else {
                    continue;
                };
                if j >= audio.len() {
                    break;
                }
                let prev = if j == 0 { 0. } else { audio[j - 1] };
                buf[56 + i].re = w * (audio[j] - 0.97 * prev);
            }
            fft.process_with_scratch(&mut buf, &mut scratch);
            let power = buf.map(|v| v.norm_sqr());
            for filter in &filters {
                let sum: f32 = filter.iter().map(|&(bin, w)| w * power[bin]).sum();
                mel.push((sum + 2f32.powi(-24)).ln());
            }
        }
        mel
    }

    fn normalize(mel: &mut [f32], frames: usize) {
        for bin in 0..128 {
            let values = mel[bin..].iter().step_by(128);
            let mean = (values.clone().map(|&x| x as f64).sum::<f64>() / frames as f64) as f32;
            let variance = values.map(|x| (x - mean).powi(2)).sum::<f32>() / (frames - 1) as f32;
            for x in mel[bin..].iter_mut().step_by(128) {
                *x = (*x - mean) / (variance.sqrt() + 1e-5);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn features() -> Features {
        let mut filters = vec![0.; 128 * 257];
        for bin in 0..128 {
            filters[bin * 257 + bin] = 1.;
        }
        Features {
            window: vec![1.; 400],
            filters,
        }
    }

    #[test]
    fn streaming_windows_match_across_boundary() {
        let f = features();
        let pcm: Vec<_> = (0..241 + 16 * 160)
            .map(|i| (i as f32 * 0.13).sin())
            .collect();
        let all = f.log_mel(&pcm, 16, -1);
        let mut parts = f.log_mel(&pcm[..241 + 8 * 160], 8, -1);
        parts.extend(f.log_mel(&pcm[8 * 160..], 8, -1));
        assert_eq!(all, parts);
    }

    #[test]
    fn invalid_audio_is_rejected() {
        let f = features();
        assert!(f.extract(&[0.; 319]).is_err());
        assert!(f.extract(&[f32::NAN; 320]).is_err());
        assert!(f.extract(&vec![0.; 35 * 16000 + 1]).is_err());
    }

    #[test]
    fn silence_is_finite_and_partial_hop_is_dropped() {
        let mel = features().extract(&[0.; 799]).unwrap();
        assert_eq!(mel, vec![0.; 4 * 128]);
    }

    #[test]
    fn centered_impulse_is_normalized_per_bin() {
        let mut audio = [0.; 800];
        audio[320] = 1.;
        let mel = features().extract(&audio).unwrap();
        // Only the three central windows include the impulse.
        for row in 0..5 {
            let expected = if (1..=3).contains(&row) {
                0.730297
            } else {
                -1.095445
            };
            for &v in &mel[row * 128..(row + 1) * 128] {
                assert!((v - expected).abs() < 1e-4);
            }
        }
    }
}
