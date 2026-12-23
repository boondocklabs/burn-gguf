//! Private CUDA replay buffers. History is [length, token, successor, ...].
//! Only length needs to be reset between requests.
use burn::{
    backend::{Dispatch, backend_extension, tensor::IntTensor},
    tensor::{DType, Int, Tensor},
};
use burn_cubecl::{CubeBackend, tensor::CubeTensor};
use cubecl::{CubeCount, CubeDim};

mod ops {
    use cubecl::prelude::*;

    #[cube]
    fn current(history: &Tensor<i32>) -> i32 {
        let n = history[0];
        if n == 0 {
            0
        } else {
            history[usize::cast_from(n) * 2]
        }
    }

    // Table contains N+1 edge offsets, then interleaved (id, successor).
    // Padding repeats the last legal edge, including its successor.
    #[cube]
    fn edge(table: &Tensor<i32>, node: i32, slot: usize) -> usize {
        let i = usize::cast_from(node);
        let first = usize::cast_from(table[i]);
        let last = usize::cast_from(table[i + 1]) - 2;
        usize::min(first + 2 * slot, last)
    }

    #[cube(launch_unchecked)]
    pub fn rows(table: &Tensor<i32>, history: &Tensor<i32>, ids: &mut Tensor<i32>) {
        let i = ABSOLUTE_POS as usize;
        if i < ids.len() {
            let node = current(history);
            if node < 0 {
                ids[i] = 0;
            } else {
                ids[i] = table[edge(table, node, i)];
            }
        }
    }

    #[cube(launch_unchecked)]
    pub fn commit(
        table: &Tensor<i32>,
        winner: &Tensor<i32>,
        history: &mut Tensor<i32>,
        token: &mut Tensor<i32>,
        position: &mut Tensor<i32>,
    ) {
        let mut node = if history[0] == 0 {
            0
        } else {
            history[usize::cast_from(history[0]) * 2]
        };
        let mut n = usize::cast_from(history[0]);
        // A negative slot is reserved for the forced-run graph. It advances
        // through singletons in one launch, stopping before any real choice.
        let forced = winner[0] < 0;
        while node >= 0 && n * 2 + 2 < history.len() {
            let i = usize::cast_from(node);
            if forced && table[i + 1] - table[i] != 2 {
                break;
            }
            let offset = if forced {
                usize::cast_from(table[i])
            } else {
                edge(table, node, usize::cast_from(winner[0]))
            };
            let id = table[offset];
            node = table[offset + 1];
            history[2 * n + 1] = id;
            history[2 * n + 2] = node;
            n += 1;
            history[0] += 1;
            token[0] = id;
            position[0] += 1;
            if !forced {
                break;
            }
        }
    }
}

#[backend_extension(Cube, Fusion)]
trait DagBackend: burn::backend::Backend {
    #[fusion(dtype = ids, shape = ids)]
    fn dag_rows(
        table: IntTensor<Self>,
        history: IntTensor<Self>,
        ids: IntTensor<Self>,
    ) -> IntTensor<Self>;

    #[fusion(meta = |_table,_winner,history,token,position| (history.clone(),token.clone(),position.clone()))]
    fn dag_commit(
        table: IntTensor<Self>,
        winner: IntTensor<Self>,
        history: IntTensor<Self>,
        token: IntTensor<Self>,
        position: IntTensor<Self>,
    ) -> (IntTensor<Self>, IntTensor<Self>, IntTensor<Self>);
}

impl DagBackend for CubeBackend {
    fn dag_rows(table: CubeTensor, history: CubeTensor, ids: CubeTensor) -> CubeTensor {
        assert_eq!(ids.dtype, DType::I32);
        // Safety: validated immutable offsets, initialized private history and
        // a bounds-checked output lane per candidate.
        unsafe {
            ops::rows::launch_unchecked(
                &ids.client,
                CubeCount::new_1d(ids.meta.shape().num_elements().div_ceil(128) as u32),
                CubeDim::new_1d(128),
                table.into_tensor_arg(),
                history.into_tensor_arg(),
                ids.clone().into_tensor_arg(),
            );
        }
        ids
    }

    fn dag_commit(
        table: CubeTensor,
        winner: CubeTensor,
        history: CubeTensor,
        token: CubeTensor,
        position: CubeTensor,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        for input in [&table, &winner, &history, &token, &position] {
            assert_eq!(input.dtype, DType::I32);
        }
        // Safety: a single writer owns the replay inputs. Only successors
        // from the checked table can enter the bounded history buffer.
        unsafe {
            ops::commit::launch_unchecked(
                &token.client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(1),
                table.into_tensor_arg(),
                winner.into_tensor_arg(),
                history.clone().into_tensor_arg(),
                token.clone().into_tensor_arg(),
                position.clone().into_tensor_arg(),
            );
        }
        (history, token, position)
    }
}

pub(super) fn rows(table: Tensor<2, Int>, history: Tensor<2, Int>, width: usize) -> Tensor<2, Int> {
    let ids = Tensor::<2, Int>::empty([1, width], (&table.device(), DType::I32));
    Tensor::from_dispatch(Dispatch::dag_rows(
        table.into_dispatch(),
        history.into_dispatch(),
        ids.into_dispatch(),
    ))
}

pub(super) type Buffers = (Tensor<2, Int>, Tensor<2, Int>, Tensor<1, Int>);

pub(super) fn commit(
    table: Tensor<2, Int>,
    winner: Tensor<2, Int>,
    (history, token, position): Buffers,
) -> Buffers {
    let (h, t, p) = Dispatch::dag_commit(
        table.into_dispatch(),
        winner.into_dispatch(),
        history.into_dispatch(),
        token.into_dispatch(),
        position.into_dispatch(),
    );
    (
        Tensor::from_dispatch(h),
        Tensor::from_dispatch(t),
        Tensor::from_dispatch(p),
    )
}
