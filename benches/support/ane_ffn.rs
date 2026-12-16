use ane::{Convolution2dDescriptor, DataType, Graph};
use burn_gguf::{
    GgufLoader,
    burn::tensor::{Device, Tensor, TensorData, activation},
};
use criterion::{Criterion, Throughput};
use std::hint::black_box;
#[path = "ane_quantized.rs"]
mod ane_quantized;
pub(crate) fn bench(c: &mut Criterion, d: &Device, path: &str) -> anyhow::Result<()> {
    let layer = std::env::var("BURN_GGUF_BENCH_ANE_LAYER")
        .ok()
        .map(|x| x.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    let m = 32;
    let loader = GgufLoader::open(path)?;
    let h = loader.tensor_info("token_embd.weight")?.shape[0] as usize;
    let inter = loader
        .tensor_info(&format!("blk.{layer}.ffn_gate.weight"))?
        .shape[1] as usize;
    let g = Graph::new();
    let matrix = std::env::var_os("ANE_MATMUL").is_some();
    let x = if matrix {
        g.placeholder([m, h], DataType::Float32)?
    } else {
        g.placeholder([1, h, 1, m], DataType::Float32)?
    };
    let load = |name: &str, a, b| -> anyhow::Result<ane::Tensor> {
        if std::env::var_os("ANE_QUANTIZED").is_some() {
            return ane_quantized::weights(
                &g,
                &loader,
                &format!("blk.{layer}.{name}.weight"),
                b,
                a,
            );
        }
        let data = loader
            .tensor(&format!("blk.{layer}.{name}.weight"))?
            .try_to_vec::<f32>()?;
        Ok(if matrix {
            g.constant(&data, [b, a])?
        } else {
            g.constant(&data, [b, a, 1, 1])?
        })
    };
    let gatew = load("ffn_gate", h, inter)?;
    let upw = load("ffn_up", h, inter)?;
    let downw = load("ffn_down", inter, h)?;
    let project = |x: &ane::Tensor, w: &ane::Tensor| {
        if matrix {
            g.matrix_multiplication(x, w, false, true)
        } else {
            g.convolution_2d(x, w, None, &Convolution2dDescriptor::default())
        }
    };
    let gate = project(&x, &gatew)?;
    let up = project(&x, &upw)?;
    let y = g.multiplication(&g.silu(&gate)?, &up)?;
    let y = project(&y, &downw)?;
    let exec = g.compile(&[y], &[], None)?;
    drop(g);
    let input = exec.input(x)?.allocate()?;
    let output = exec.output(y)?.allocate()?;
    let gate = loader.tensor_gpu(&format!("blk.{layer}.ffn_gate.weight"), d)?;
    let up = loader.tensor_gpu(&format!("blk.{layer}.ffn_up.weight"), d)?;
    let down = loader.tensor_gpu(&format!("blk.{layer}.ffn_down.weight"), d)?;
    let values = (0..m * h)
        .map(|i| ((i * 17 % 101) as f32 - 50.) / 100.)
        .collect::<Vec<_>>();
    let xt = Tensor::<2>::from_data(TensorData::new(values.clone(), [m, h]), d);
    let metal = || {
        down.matmul(
            activation::silu(gate.matmul(xt.clone(), 0)) * up.matmul(xt.clone(), 0),
            0,
        )
    };
    let reference = metal().try_to_data()?.try_to_vec::<f32>()?;
    let mut packed = vec![0.; m * h];
    let upload = |packed: &mut [f32]| -> anyhow::Result<()> {
        let v = xt.clone().try_to_data()?.try_to_vec::<f32>()?;
        if matrix {
            packed.copy_from_slice(&v);
        } else {
            for row in 0..m {
                for col in 0..h {
                    packed[col * m + row] = v[row * h + col];
                }
            }
        }
        input.copy_from_f32(packed)?;
        Ok(())
    };
    let mut actual = vec![0.; m * h];
    let download = |actual: &mut [f32]| -> anyhow::Result<_> {
        let v = output.read_f32()?;
        if matrix {
            actual.copy_from_slice(&v);
        } else {
            for row in 0..m {
                for col in 0..h {
                    actual[row * h + col] = v[col * m + row];
                }
            }
        }
        let result = Tensor::<2>::from_data(TensorData::new(actual.to_vec(), [m, h]), d);
        Ok(result.try_to_data()?)
    };
    let execute = || exec.run(&[&input], Some(&[&output]), None);
    upload(&mut packed)?;
    execute()?;
    download(&mut actual)?;
    let norm = reference.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
    let error = reference
        .iter()
        .zip(&actual)
        .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
        .sum::<f64>();
    anyhow::ensure!(
        actual.iter().all(|x| x.is_finite()),
        "nonfinite ANE outputs"
    );
    println!(
        "relative_rmse={} max_error={}",
        (error / norm).sqrt(),
        reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    );
    let mut group = c.benchmark_group("gpu/ane_ffn");
    group.throughput(Throughput::Elements(m as u64));
    group.bench_function("metal_readback", |b| {
        b.iter(|| black_box(metal().try_to_data().unwrap()))
    });
    group.bench_function("ane_execute", |b| b.iter(|| execute().unwrap()));
    group.bench_function("ane_with_bridge", |b| {
        b.iter(|| {
            upload(&mut packed).unwrap();
            execute().unwrap();
            black_box(download(&mut actual).unwrap())
        })
    });
    group.finish();
    exec.purge_compiled_model()?;
    Ok(())
}
