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

    // N+1 offsets, N preferred edge offsets, then (id, successor) pairs.
    // Padding repeats the last legal edge, including its successor.
    #[cube]
    fn edge(table: &Tensor<i32>, node: i32, slot: usize) -> usize {
        let i = usize::cast_from(node);
        let first = usize::cast_from(table[i]);
        let last = usize::cast_from(table[i + 1]) - 2;
        usize::min(first + 2 * slot, last)
    }

    #[cube]
    fn draft(table: &Tensor<i32>, node: i32) -> i32 {
        table[usize::cast_from(table[0]) / 2 + 1 + usize::cast_from(node)]
    }

    #[cube(launch_unchecked)]
    pub fn rows(
        table: &Tensor<i32>,
        history: &Tensor<i32>,
        anchor: &Tensor<i32>,
        ids: &mut Tensor<i32>,
        input: &mut Tensor<i32>,
        #[comptime] width: usize,
    ) {
        let i = ABSOLUTE_POS as usize;
        let choices = ids.shape(1);
        if i < choices {
            let mut node = current(history);
            let mut id = anchor[0];
            for row in 0..width {
                if comptime!(width > 1) && i == 0 {
                    input[row] = id;
                }
                let dest = row * choices + i;
                if node < 0 {
                    ids[dest] = 0;
                } else {
                    ids[dest] = table[edge(table, node, i)];
                    if comptime!(width > 1) {
                        let preferred = draft(table, node);
                        if preferred < 0 {
                            node = -1;
                            id = 0;
                        } else {
                            let offset = usize::cast_from(preferred);
                            id = table[offset];
                            node = table[offset + 1];
                        }
                    }
                }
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
        let mut row = 0usize.runtime();
        while node >= 0 && n * 2 + 2 < history.len() {
            let i = usize::cast_from(node);
            if forced && table[i + 1] - table[i] != 2 {
                break;
            }
            let preferred = draft(table, node);
            // Leave long deterministic spans for batched prefill.
            if !forced && row > 0 && preferred < 0 {
                break;
            }
            let offset = if forced {
                usize::cast_from(table[i])
            } else {
                edge(
                    table,
                    node,
                    usize::cast_from(winner[row * winner.stride(0)]),
                )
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
                row += 1;
                // The target always supplies the next token. A mismatch
                // invalidates the draft suffix, including its KV entries.
                if row == winner.len() || i32::cast_from(offset) != preferred {
                    break;
                }
            }
        }
    }
}

#[backend_extension(Cube, Fusion)]
trait DagBackend: burn::backend::Backend {
    #[fusion(meta = |_table,_history,_anchor,ids,input| (ids.clone(),input.clone()))]
    fn dag_rows(
        table: IntTensor<Self>,
        history: IntTensor<Self>,
        anchor: IntTensor<Self>,
        ids: IntTensor<Self>,
        input: IntTensor<Self>,
    ) -> (IntTensor<Self>, IntTensor<Self>);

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
    fn dag_rows(
        table: CubeTensor,
        history: CubeTensor,
        anchor: CubeTensor,
        ids: CubeTensor,
        input: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        assert_eq!(ids.dtype, DType::I32);
        let width = ids.meta.shape()[0];
        let choices = ids.meta.shape()[1];
        // Safety: validated immutable offsets, initialized private history and
        // a bounds-checked output lane per candidate.
        unsafe {
            ops::rows::launch_unchecked(
                &ids.client,
                CubeCount::new_1d(choices.div_ceil(128) as u32),
                CubeDim::new_1d(128),
                table.into_tensor_arg(),
                history.into_tensor_arg(),
                anchor.into_tensor_arg(),
                ids.clone().into_tensor_arg(),
                input.clone().into_tensor_arg(),
                width,
            );
        }
        (ids, input)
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

pub(super) fn rows(
    table: Tensor<2, Int>,
    history: Tensor<2, Int>,
    anchor: Tensor<2, Int>,
    choices: usize,
    width: usize,
) -> (Tensor<2, Int>, Tensor<2, Int>) {
    // Packed matvec indexes candidates linearly. Keep every row 16-byte aligned.
    let choices = if width > 1 {
        choices.next_multiple_of(4)
    } else {
        choices
    };
    let ids = Tensor::<2, Int>::empty([width, choices], (&table.device(), DType::I32));
    let input = Tensor::<2, Int>::empty([1, width], (&table.device(), DType::I32));
    let (ids, input) = Dispatch::dag_rows(
        table.into_dispatch(),
        history.into_dispatch(),
        anchor.clone().into_dispatch(),
        ids.into_dispatch(),
        input.into_dispatch(),
    );
    (
        if width == 1 {
            anchor
        } else {
            Tensor::from_dispatch(input)
        },
        Tensor::from_dispatch(ids),
    )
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
