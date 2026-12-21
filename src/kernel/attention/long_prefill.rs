//! Ada prefill for North's 32 query heads, four KV heads and 128 channels.
//! Each warp owns 16 queries of one head. Four warps share two alternating
//! stages, each with 32 rows of keys and values. Queries stay in registers.
use cmma::{MatrixIdent, MmaDefinition};
use cubecl::prelude::barrier::{Barrier, copy_async};
use cubecl::prelude::*;
use half::f16;

const LOG2_E: f32 = std::f32::consts::LOG2_E;
// CubeK scales the probabilities by 2^15 before rounding them to half.
const MAX_OFFSET: f32 = 15.0 * std::f32::consts::LN_2;

// Copy 16-byte lines directly from the ring. Clamp masked tail rows so even
// speculative reads stay in bounds. XOR the line with the low row bits to
// keep the eight rows read by ldmatrix in distinct shared memory banks.
#[cube]
fn stage(
    k: &Tensor<f16>,
    v: &Tensor<f16>,
    sm: &mut [f16],
    slot: usize,
    base: usize,
    first: usize,
    keys: usize,
    pitch: usize,
    origin: usize,
    #[comptime] warps: usize,
) {
    #[unroll]
    for i in 0..comptime!(16 / warps) {
        let line = UNIT_POS as usize + i * warps * 32;
        let row = line / 16;
        let logical = origin + (first + row).min(keys - 1);
        let physical = select(logical >= pitch, logical - pitch, logical);
        let src = base + physical * 128 + line % 16 * 8;
        let dst = slot + (line ^ (row % 8)) * 8;
        copy_async(&k[src..src + 8], &mut sm[dst..dst + 8], 8u32);
        copy_async(&v[src..src + 8], &mut sm[dst + 4096..dst + 4104], 8u32);
    }
}

#[cube(launch_unchecked)]
pub(super) fn long_attention(
    q: &Tensor<f32>,
    k: &Tensor<f16>,
    v: &Tensor<f16>,
    out: &mut Tensor<f32>,
    keys: usize,
    pitch: usize,
    origin: usize,
    seq: usize,
    window: usize,
    scale: f32,
    #[comptime] warps: usize,
) {
    let lane = UNIT_POS_PLANE as usize;
    let h = CUBE_POS_Y as usize * warps + PLANE_POS as usize;
    let token = seq - 16 - CUBE_POS_X as usize * 16;
    let base = h / 8 * pitch * 128;
    let pos = keys - seq + token;
    // Follow CubeK's staged walk exactly. Process the common unmasked
    // interior first, then the leading and trailing partial tiles. The
    // dispatch guarantees at least one whole tile for every query block.
    let first = (pos + 1).max(window) - window;
    let first_whole = ((pos + 16).max(window) - window + 31) / 32;
    let end_whole = (pos + 1) / 32;
    let count = end_whole - first_whole;
    let leading = first_whole - first / 32;
    let steps = (pos + 16 + 31) / 32 - first / 32;
    let mut sm = Shared::<[f16]>::new_aligned_slice(16384usize, 16usize);
    let barrier = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    stage(
        k,
        v,
        &mut sm[0..16384],
        0usize,
        base,
        first_whole * 32,
        keys,
        pitch,
        origin,
        warps,
    );
    barrier.commit_copy_async();
    let mma = MmaDefinition::<f16, f16, f32>::new(16usize, 8usize, 16usize);
    // m16n8k16 A registers hold pairs, ordered by 8-column strip
    // and then by the upper/lower eight rows of the query tile.
    let mut query = Array::<Vector<f16, Const<2>>>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        let row = token + lane / 4 + i % 2 * 8;
        let col = i / 2 * 8 + lane % 4 * 2;
        let index = (row * 32 + h) * 128 + col;
        let mut pair = Vector::<f16, Const<2>>::empty();
        pair.insert(0usize, f16::cast_from(q[index]));
        pair.insert(1usize, f16::cast_from(q[index + 1]));
        query[i] = pair;
    }
    let mut acc = Array::<Vector<f32, Const<1>>>::new(64usize);
    #[unroll]
    for i in 0..64usize {
        acc[i] = Vector::new(0.0f32);
    }
    let mut running_max = Array::<f32>::new(2usize);
    let mut denominator = Array::<f32>::new(2usize);
    #[unroll]
    for r in 0..2usize {
        running_max[r] = f32::MIN;
        denominator[r] = 0.0f32;
    }
    let mut start = first_whole * 32;
    for step in 0..steps {
        let slot = step % 2 * 8192;
        barrier.arrive_and_wait();
        let next = step + 1;
        let mut next_start = start + 32;
        if next == count && leading != 0 {
            next_start = first / 32 * 32;
        }
        if next == count + leading {
            next_start = end_whole * 32;
        }
        if next < steps {
            stage(
                k,
                v,
                &mut sm[0..16384],
                8192 - slot,
                base,
                next_start,
                keys,
                pitch,
                origin,
                warps,
            );
            barrier.commit_copy_async();
        }
        // Q K^T. Each x4 load supplies two adjacent m16n8k16 products.
        let mut scores = Array::<Vector<f32, Const<1>>>::new(16usize);
        #[unroll]
        for i in 0..16usize {
            scores[i] = Vector::new(0.0f32);
        }
        #[unroll]
        for d in 0..8usize {
            let mut a = Array::<Vector<f16, Const<2>>>::new(4usize);
            #[unroll]
            for i in 0..4usize {
                a[i] = query[d * 4 + i];
            }
            #[unroll]
            for group in 0..2usize {
                let offset = slot
                    + (group * 16 + lane / 16 * 8 + lane % 8) * 128
                    + ((d * 2 + lane / 8 % 2) ^ (lane % 8)) * 8;
                let mut four = Array::<Vector<f16, Const<2>>>::new(4usize);
                mma.load_matrix_inplace(
                    &sm[offset..offset + 8],
                    &mut four,
                    MatrixIdent::B,
                    4usize,
                    false,
                );
                #[unroll]
                for part in 0..2usize {
                    let j = comptime!(group * 2 + part);
                    let mut b = Array::<Vector<f16, Const<2>>>::new(2usize);
                    b[0] = four[part * 2];
                    b[1] = four[part * 2 + 1];
                    let mut c = Array::<Vector<f32, Const<1>>>::new(4usize);
                    #[unroll]
                    for i in 0..4usize {
                        c[i] = scores[j * 4 + i];
                    }
                    mma.execute_inplace(&a, &b, &mut c);
                    #[unroll]
                    for i in 0..4usize {
                        scores[j * 4 + i] = c[i];
                    }
                }
            }
        }
        // CubeK applies the scale before the mask on partial tiles.
        // On whole tiles it scales the raw maximum after reduction.
        let masked = step >= count;
        if masked {
            #[unroll]
            for i in 0..16usize {
                let row = pos + lane / 4 + i % 4 / 2 * 8;
                let key = start + i / 4 * 8 + lane % 4 * 2 + i % 2;
                scores[i] = Vector::new(select(
                    key <= row && key + window > row,
                    scores[i].extract(0usize) * scale,
                    f32::NEG_INFINITY,
                ));
            }
        }
        let s = select(masked, 1.0f32, scale);
        // Each lane owns eight scores in each of two rows. Preserve
        // the serial additions and the order of the two XOR shuffles.
        let mut correction = Array::<f32>::new(2usize);
        #[unroll]
        for r in 0..2usize {
            let mut best = scores[r * 2].extract(0usize);
            #[unroll]
            for i in 1..8usize {
                best = f32::max(best, scores[i / 2 * 4 + r * 2 + i % 2].extract(0usize));
            }
            best = f32::max(best, plane_shuffle_xor(best, 1u32));
            best = f32::max(best, plane_shuffle_xor(best, 2u32));
            let new_max = f32::max(running_max[r], best * s - MAX_OFFSET);
            let mut sum = 0.0f32;
            #[unroll]
            for i in 0..8usize {
                let idx = i / 2 * 4 + r * 2 + i % 2;
                let p = f32::exp2(scores[idx].extract(0usize) * (s * LOG2_E) - new_max * LOG2_E);
                scores[idx] = Vector::new(p);
                sum += p;
            }
            sum += plane_shuffle_xor(sum, 1u32);
            sum += plane_shuffle_xor(sum, 2u32);
            correction[r] = f32::exp(running_max[r] - new_max);
            denominator[r] = denominator[r] * correction[r] + sum;
            running_max[r] = new_max;
        }
        // Correct the old sum once, then add both P V products with
        // transposed value loads and FP32 accumulators.
        #[unroll]
        for t in 0..2usize {
            let mut a = Array::<Vector<f16, Const<2>>>::new(4usize);
            #[unroll]
            for i in 0..4usize {
                let mut pair = Vector::<f16, Const<2>>::empty();
                #[unroll]
                for z in 0..2usize {
                    pair.insert(z, f16::cast_from(scores[t * 8 + i * 2 + z].extract(0usize)));
                }
                a[i] = pair;
            }
            #[unroll]
            for group in 0..8usize {
                let offset = slot
                    + 4096
                    + (t * 16 + lane % 16) * 128
                    + ((group * 2 + lane / 16) ^ (lane % 8)) * 8;
                let mut four = Array::<Vector<f16, Const<2>>>::new(4usize);
                mma.load_matrix_inplace(
                    &sm[offset..offset + 8],
                    &mut four,
                    MatrixIdent::B,
                    4usize,
                    true,
                );
                #[unroll]
                for part in 0..2usize {
                    let j = comptime!(group * 2 + part);
                    let mut b = Array::<Vector<f16, Const<2>>>::new(2usize);
                    b[0] = four[part * 2];
                    b[1] = four[part * 2 + 1];
                    let mut c = Array::<Vector<f32, Const<1>>>::new(4usize);
                    #[unroll]
                    for i in 0..4usize {
                        c[i] = acc[j * 4 + i];
                        if comptime!(t == 0) {
                            c[i] *= Vector::new(correction[i / 2]);
                        }
                    }
                    mma.execute_inplace(&a, &b, &mut c);
                    #[unroll]
                    for i in 0..4usize {
                        acc[j * 4 + i] = c[i];
                    }
                }
            }
        }
        start = next_start;
    }
    #[unroll]
    for i in 0..64usize {
        let row = token + lane / 4 + i % 4 / 2 * 8;
        let col = i / 4 * 8 + lane % 4 * 2 + i % 2;
        out[(row * 32 + h) * 128 + col] =
            acc[i].extract(0usize) * f32::recip(denominator[i % 4 / 2]);
    }
}
