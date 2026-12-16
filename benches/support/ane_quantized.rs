//! Repack GGUF K quants into ANE's blockwise constant representation.
//! This changes storage layout, not the number of quantization levels.
use ane::{BlockwiseQuantization, Graph, Tensor, WeightDataType};
use burn_gguf::GgufLoader;
fn half(p: &[u8]) -> f32 {
    half::f16::from_le_bytes([p[0], p[1]]).to_f32()
}
pub fn weights(
    g: &Graph,
    l: &GgufLoader,
    name: &str,
    rows: usize,
    cols: usize,
) -> anyhow::Result<Tensor> {
    let format = l.tensor_info(name)?.kind;
    anyhow::ensure!(
        matches!(format, 12 | 13 | 14) && cols % 256 == 0,
        "ANE blockwise probe supports Q4_K, Q5_K, Q6_K"
    );
    let raw = l.packed_tensor_bytes(name)?;
    let size = match format {
        12 => 144,
        13 => 176,
        _ => 210,
    };
    let mut codes = vec![0u8; rows * cols / if format == 12 { 2 } else { 1 }];
    let mut scales = Vec::with_capacity(rows * cols / 32);
    let mut offsets = Vec::with_capacity(rows * cols / 32);
    for (bi, p) in raw.chunks_exact(size).enumerate() {
        for group in 0..8 {
            let (scale, offset) = if format == 14 {
                let sc = p[192 + (group / 4) * 8 + (group % 4) * 2] as i8;
                // Q6 scales change halfway through each 32-value group; append
                // 16-value blocks below instead.
                (half(&p[208..]) * sc as f32, 0.)
            } else {
                let s = &p[4..16];
                let sc = if group < 4 {
                    s[group] & 63
                } else {
                    (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4)
                };
                let mn = if group < 4 {
                    s[group + 4] & 63
                } else {
                    (s[group + 4] >> 4) | ((s[group] >> 6) << 4)
                };
                let scale = half(p) * sc as f32;
                let minimum = half(&p[2..]) * mn as f32;
                if scale == 0. {
                    (1., minimum)
                } else {
                    (scale, minimum / scale)
                }
            };
            if format != 14 {
                scales.push(scale);
                offsets.push(offset);
            }
            for j in 0..32 {
                let i = bi * 256 + group * 32 + j;
                if format == 14 {
                    if j % 16 == 0 {
                        scales.push(
                            half(&p[208..])
                                * (p[192 + (group / 4) * 8 + (group % 4) * 2 + j / 16] as i8)
                                    as f32,
                        );
                    }
                    let lo = (p[(group / 4) * 64 + (group % 2) * 32 + j]
                        >> (4 * ((group % 4) / 2)))
                        & 15;
                    let hi = (p[128 + (group / 4) * 32 + j] >> (2 * (group % 4))) & 3;
                    codes[i] = ((lo | (hi << 4)) as i8 - 32) as u8;
                } else {
                    let sc = if group < 4 {
                        p[4 + group] & 63
                    } else {
                        (p[8 + group] & 15) | ((p[group] >> 6) << 4)
                    };
                    let mut code = if sc == 0 || half(p) == 0. {
                        0
                    } else {
                        (p[if format == 12 { 16 } else { 48 } + (group / 2) * 32 + j]
                            >> (4 * (group % 2)))
                            & 15
                    };
                    if format == 13 && sc != 0 && half(p) != 0. {
                        code |= ((p[16 + j] >> group) & 1) << 4;
                    }
                    if format == 12 {
                        codes[i / 2] |= code << ((i % 2) * 4);
                    } else {
                        codes[i] = code;
                    }
                }
            }
        }
    }
    let group = if format == 14 { 16 } else { 32 };
    eprintln!(
        "quantized {name}: codes={} scales={} scale_range={:?}..{:?} offset_range={:?}..{:?} fp16_offset_overflows={}",
        codes.len(),
        scales.len(),
        scales.iter().copied().reduce(f32::min),
        scales.iter().copied().reduce(f32::max),
        offsets.iter().copied().reduce(f32::min),
        offsets.iter().copied().reduce(f32::max),
        offsets
            .iter()
            .filter(|&&x| !half::f16::from_f32(x).is_finite())
            .count()
    );
    let dtype = match format {
        12 => WeightDataType::UInt4,
        13 => WeightDataType::UInt8,
        _ => WeightDataType::Int8,
    };
    if std::env::var_os("ANE_MATMUL").is_some() {
        return Ok(g.blockwise_weights(
            &codes,
            [rows, cols],
            &BlockwiseQuantization {
                data_type: dtype,
                scales: &scales,
                scale_shape: [rows, cols / group],
                offsets: if format == 14 { None } else { Some(&offsets) },
                zero_points: None,
            },
        )?);
    }
    Ok(g.blockwise_weights(
        &codes,
        [rows, cols, 1, 1],
        &BlockwiseQuantization {
            data_type: match format {
                12 => WeightDataType::UInt4,
                13 => WeightDataType::UInt8,
                _ => WeightDataType::Int8,
            },
            scales: &scales,
            scale_shape: [rows, cols / group, 1, 1],
            offsets: if format == 14 { None } else { Some(&offsets) },
            zero_points: None,
        },
    )?)
}

pub fn smoke() -> anyhow::Result<()> {
    use ane::{Convolution2dDescriptor, DataType};
    for bits in [4, 8] {
        let g = Graph::new();
        let x = g.placeholder([1, 64, 1, 32], DataType::Float32)?;
        let codes = if bits == 4 {
            vec![0x11u8; 128 * 64 / 2]
        } else {
            vec![1u8; 128 * 64]
        };
        let groups = if std::env::var_os("ANE_PER_CHANNEL").is_some() {
            1
        } else {
            2
        };
        let scales = vec![0.125f32; 128 * groups];
        let offsets = vec![0.5f32; 128 * groups];
        let w = g.blockwise_weights(
            &codes,
            [128, 64, 1, 1],
            &BlockwiseQuantization {
                data_type: if bits == 4 {
                    WeightDataType::UInt4
                } else {
                    WeightDataType::UInt8
                },
                scales: &scales,
                scale_shape: [128, groups, 1, 1],
                offsets: if std::env::var_os("ANE_ZERO_OFFSET").is_some() {
                    None
                } else {
                    Some(&offsets)
                },
                zero_points: None,
            },
        )?;
        let y = g.convolution_2d(&x, &w, None, &Convolution2dDescriptor::default())?;
        let exec = g.compile(&[y], &[], None)?;
        let input = exec.input(x)?.allocate()?;
        input.copy_from_f32(&vec![1.; 64 * 32])?;
        let values = exec.run(&[&input], None, None)?;
        let values = values[0].read_f32()?;
        let expected = if std::env::var_os("ANE_ZERO_OFFSET").is_some() {
            8.
        } else {
            4.
        };
        anyhow::ensure!(
            values.iter().all(|&v| v == expected),
            "INT{bits} result mismatch"
        );
        println!(
            "INT{bits} blockwise constant + ANE convolution: {} exact checks passed, {} source constant bytes",
            values.len(),
            exec.report().constant_bytes
        );
        exec.purge_compiled_model()?;
    }
    Ok(())
}
