//! Transactional GPU interpreter. The uploaded program and the old stack
//! are read-only. Only successful trials replace the committed tensor.
use super::*;
use burn::{
    backend::{Dispatch, backend_extension, tensor::IntTensor},
    tensor::{DType, Int, IntDType, Tensor, TensorData},
};
use burn_cubecl::{CubeBackend, tensor::CubeTensor};
use cubecl::{CubeCount, CubeDim};

mod ops {
    use cubecl::prelude::*;

    #[cube]
    fn compatible(a: i32, b: i32, code: &Tensor<i32>) -> bool {
        let mut ok = a == 0 || b == 0 || a == b;
        if !ok {
            let start = usize::cast_from(code[0]);
            for i in 0..usize::cast_from(code[start]) {
                if code[start + 1 + 2 * i] == a && code[start + 2 + 2 * i] == b {
                    ok = true;
                }
            }
        }
        ok
    }

    // Header: verdict, scope depth, bindings, values, expectations, calls.
    // Seven equally sized columns hold scope marks, key/type pairs,
    // values, expectations, and call signature/parameter pairs.
    #[cube(launch_unchecked)]
    pub fn semantic_step(old: &Tensor<i32>, code: &Tensor<i32>, out: &mut Tensor<i32>) {
        let cap = (out.len() - 6) / 7;
        // Parallel snapshot, then one ordered stream of stack effects.
        let mut i = UNIT_POS_X as usize;
        while i < out.len() {
            out[i] = old[i];
            i += CUBE_DIM_X as usize;
        }
        sync_cube();
        if UNIT_POS_X != 0 {
            terminate!();
        }
        let mut depth = usize::cast_from(out[1]);
        let mut bindings = usize::cast_from(out[2]);
        let mut values = usize::cast_from(out[3]);
        let mut expected = usize::cast_from(out[4]);
        let mut calls = usize::cast_from(out[5]);
        let mut pc = usize::cast_from(code[1]);
        out[0] = 1;
        while pc < code.len() {
            let op = code[pc];
            let mut a = code[pc + 1];
            let mut b = code[pc + 2];
            pc += 3;
            if op == 1 {
                if depth == cap {
                    out[0] = -1;
                    break;
                }
                out[6 + depth] = i32::cast_from(bindings);
                depth += 1;
            } else if op == 2 {
                depth -= 1;
                bindings = usize::cast_from(out[6 + depth]);
            } else if op == 3 {
                if values == cap {
                    out[0] = -1;
                    break;
                }
                out[6 + 3 * cap + values] = a;
                values += 1;
            } else if op == 4 {
                if bindings == cap {
                    out[0] = -1;
                    break;
                }
                values -= 1;
                out[6 + cap + bindings] = a;
                out[6 + 2 * cap + bindings] = out[6 + 3 * cap + values];
                bindings += 1;
            } else if op == 5 || op == 6 {
                if op == 6 {
                    values -= 1;
                    let owner = out[6 + 3 * cap + values];
                    let map = usize::cast_from(a);
                    a = -1;
                    b = 0;
                    for i in 0..usize::cast_from(code[map]) {
                        if code[map + 1 + 3 * i] == owner {
                            a = code[map + 2 + 3 * i];
                            b = code[map + 3 + 3 * i];
                            break;
                        }
                    }
                }
                for j in 0..bindings {
                    let i = bindings - 1 - j;
                    if out[6 + cap + i] == a {
                        b = out[6 + 2 * cap + i];
                        break;
                    }
                }
                if b < 0 {
                    out[0] = 0;
                    break;
                }
                if values == cap {
                    out[0] = -1;
                    break;
                }
                out[6 + 3 * cap + values] = b;
                values += 1;
            } else if op == 7 {
                if expected == cap {
                    out[0] = -1;
                    break;
                }
                out[6 + 4 * cap + expected] = a;
                expected += 1;
            } else if op == 8 {
                values -= 1;
                if !compatible(
                    out[6 + 4 * cap + expected - 1],
                    out[6 + 3 * cap + values],
                    code,
                ) {
                    out[0] = 0;
                    break;
                }
            } else if op == 9 {
                expected -= 1;
            } else if op == 13 || op == 14 {
                let map = usize::cast_from(a);
                let top = out[6 + 3 * cap + values - 1];
                let mut bad = false;
                if op == 13 {
                    for j in 0..usize::cast_from(code[map]) {
                        if top == code[map + 1 + j] {
                            bad = true;
                        }
                    }
                } else {
                    values -= 2;
                    let lhs = out[6 + 3 * cap + values];
                    for j in 0..usize::cast_from(code[map]) {
                        if lhs == code[map + 1 + 2 * j] && top == code[map + 2 + 2 * j] {
                            bad = true;
                        }
                    }
                }
                if bad {
                    out[0] = 0;
                    break;
                }
            } else if op == 10 {
                values -= 1;
                let ty = out[6 + 3 * cap + values];
                if ty != 0 && code[2 + usize::cast_from(ty)] == 0 {
                    out[0] = 0;
                    break;
                }
                if calls == cap {
                    out[0] = -1;
                    break;
                }
                out[6 + 5 * cap + calls] = ty;
                out[6 + 6 * cap + calls] = 0;
                calls += 1;
            } else if op == 11 {
                let ty = out[6 + 5 * cap + calls - 1];
                let idx = out[6 + 6 * cap + calls - 1];
                values -= 1;
                if ty != 0 {
                    let sig = usize::cast_from(code[2 + usize::cast_from(ty)]);
                    if idx >= code[sig] {
                        out[0] = 0;
                        break;
                    }
                    if !compatible(
                        code[sig + 2 + usize::cast_from(idx)],
                        out[6 + 3 * cap + values],
                        code,
                    ) {
                        out[0] = 0;
                        break;
                    }
                }
                out[6 + 6 * cap + calls - 1] += 1;
            } else {
                calls -= 1;
                let ty = out[6 + 5 * cap + calls];
                let mut result = 0i32.runtime();
                if ty != 0 {
                    let sig = usize::cast_from(code[2 + usize::cast_from(ty)]);
                    if out[6 + 6 * cap + calls] != code[sig] {
                        out[0] = 0;
                        break;
                    }
                    result = code[sig + 1];
                }
                if values == cap {
                    out[0] = -1;
                    break;
                }
                out[6 + 3 * cap + values] = result;
                values += 1;
            }
        }
        out[1] = i32::cast_from(depth);
        out[2] = i32::cast_from(bindings);
        out[3] = i32::cast_from(values);
        out[4] = i32::cast_from(expected);
        out[5] = i32::cast_from(calls);
    }
}

#[backend_extension(Cube, Fusion)]
trait StackBackend: burn::backend::Backend {
    #[fusion(dtype=out,shape=out)]
    fn semantic_step(
        old: IntTensor<Self>,
        code: IntTensor<Self>,
        out: IntTensor<Self>,
    ) -> IntTensor<Self>;
}

impl StackBackend for CubeBackend {
    fn semantic_step(old: CubeTensor, code: CubeTensor, out: CubeTensor) -> CubeTensor {
        // Safety: one block with disjoint copy lanes and a single interpreter.
        // The private encoder validates stack shape, type IDs and table
        // offsets. The kernel checks every push.
        unsafe {
            ops::semantic_step::launch_unchecked(
                &out.client,
                CubeCount::new_1d(1),
                CubeDim::new_1d(128),
                old.into_tensor_arg(),
                code.into_tensor_arg(),
                out.clone().into_tensor_arg(),
            );
        }
        out
    }
}

#[derive(Default)]
struct Encoder {
    symbols: HashMap<Symbol, i32>,
    types: HashMap<Type, i32>,
}

impl Encoder {
    fn symbol(&mut self, s: &Symbol) -> i32 {
        let next = self.symbols.len() as i32;
        *self.symbols.entry(s.clone()).or_insert(next)
    }

    fn ty(&mut self, t: &Type) -> i32 {
        if *t == Type::Unknown {
            return 0;
        }
        if let Some(&id) = self.types.get(t) {
            return id;
        }
        if let Type::Function { params, result } = t {
            for p in params {
                self.ty(p);
            }
            self.ty(result);
        }
        let id = self.types.len() as i32 + 1;
        self.types.insert(t.clone(), id);
        id
    }

    fn lookup(&mut self, s: &Symbol, p: &dyn SymbolProvider) -> i32 {
        match p.lookup(s) {
            Lookup::Missing => -1,
            Lookup::Unknown => 0,
            Lookup::Found(t) => self.ty(&t),
        }
    }

    fn encode(&mut self, ops: &[Op], provider: &dyn SymbolProvider) -> Result<Vec<i32>> {
        use Op::*;
        let mut tape = Vec::new();
        let mut maps = Vec::new();
        for op in ops {
            let inst = match op {
                EnterScope => [1, 0, 0],
                LeaveScope => [2, 0, 0],
                Push(t) => [3, self.ty(t), 0],
                Bind(s) => [4, self.symbol(s), 0],
                Resolve(s) => [5, self.symbol(s), self.lookup(s, provider)],
                Member(name) => {
                    let owners: Vec<_> = self
                        .types
                        .iter()
                        .filter_map(|(t, &i)| {
                            if let Type::Named(n) = t {
                                Some((i, n.clone()))
                            } else {
                                None
                            }
                        })
                        .collect();
                    let mut map = vec![owners.len() as i32];
                    for (id, n) in owners {
                        let key = Symbol::member(n, name);
                        map.extend([id, self.symbol(&key), self.lookup(&key, provider)]);
                    }
                    maps.push((tape.len() + 1, map));
                    [6, 0, 0]
                }
                Expect(t) => [7, self.ty(t), 0],
                Check => [8, 0, 0],
                EndExpect => [9, 0, 0],
                BeginCall => [10, 0, 0],
                Argument => [11, 0, 0],
                EndCall => [12, 0, 0],
                Require(bound) => {
                    let mut map = vec![0];
                    for (t, i) in &self.types {
                        if !bound(t) {
                            map.push(*i);
                        }
                    }
                    map[0] = (map.len() - 1) as i32;
                    maps.push((tape.len() + 1, map));
                    [13, 0, 0]
                }
                Compare(predicate) => {
                    let mut map = vec![0];
                    for (rhs, j) in &self.types {
                        for (lhs, i) in &self.types {
                            if !predicate(lhs, rhs) {
                                map.extend([*i, *j]);
                            }
                        }
                    }
                    map[0] = ((map.len() - 1) / 2) as i32;
                    maps.push((tape.len() + 1, map));
                    [14, 0, 0]
                }
            };
            tape.extend(inst);
        }
        let mut code = vec![0; 3 + self.types.len()];
        let id = |t: &Type| self.types.get(t).copied().unwrap_or(0);
        let mut functions = vec![];
        for (ty, &index) in &self.types {
            if let Type::Function { params, result } = ty {
                code[index as usize + 2] = i32::try_from(code.len())?;
                code.extend([params.len() as i32, id(result)]);
                code.extend(params.iter().map(id));
                functions.push((ty, index));
            }
        }
        code[0] = i32::try_from(code.len())?;
        code.push(0);
        for &(a, i) in &functions {
            for &(b, j) in &functions {
                if i != j && a.accepts(b) {
                    code.extend([i, j]);
                }
            }
        }
        for &(expected, actual) in provider.coercions() {
            if let (Some(a), Some(b)) = (
                self.types.get(&Type::Named(expected.into())),
                self.types.get(&Type::Named(actual.into())),
            ) {
                code.extend([*a, *b]);
            }
        }
        let pairs = code[0] as usize;
        code[pairs] = ((code.len() - code[0] as usize - 1) / 2) as i32;
        for (slot, map) in maps {
            tape[slot] = i32::try_from(code.len())?;
            code.extend(map);
        }
        code[1] = i32::try_from(code.len())?;
        code.extend(tape);
        ensure!(code.len() < i32::MAX as usize, "semantic program too large");
        Ok(code)
    }
}

/// CUDA stack with bounded columns and atomic trial/commit semantics.
/// Use a single stable provider snapshot for the lifetime of the stack.
pub struct DeviceStack {
    state: Tensor<1, Int>,
    shape: Shape,
    encoder: Encoder,
}

impl DeviceStack {
    pub fn new(device: &Device, capacity: usize) -> Result<Self> {
        ensure!(
            crate::target::Target::of(device) == crate::target::Target::Cuda
                && (1..=65536).contains(&capacity),
            "expected CUDA and stack capacity 1..=65536"
        );
        Ok(Self {
            state: Tensor::<1, Int>::zeros([6 + 7 * capacity], device).cast(IntDType::I32),
            shape: Shape::default(),
            encoder: Encoder::default(),
        })
    }

    /// False means a contradiction. Resource exhaustion and malformed
    /// programs return errors. Either outcome preserves the last commit.
    pub fn apply(&mut self, ops: &[Op], provider: &dyn SymbolProvider) -> Result<bool> {
        if ops.is_empty() {
            return Ok(true);
        }
        let mut shape = self.shape;
        for op in ops {
            shape.apply(op)?;
        }
        let tape = self.encoder.encode(ops, provider)?;
        let len = tape.len();
        let device = self.state.device();
        let code =
            Tensor::<1, Int>::from_data(TensorData::new(tape, [len]), &device).cast(IntDType::I32);
        let out = Tensor::<1, Int>::empty(self.state.dims(), (&device, DType::I32));
        let next = Tensor::<1, Int>::from_dispatch(Dispatch::semantic_step(
            self.state.clone().into_dispatch(),
            code.into_dispatch(),
            out.into_dispatch(),
        ));
        let status = next
            .clone()
            .slice([0..1])
            .try_to_data()?
            .try_to_vec::<i32>()?[0];
        ensure!(status >= 0, "semantic stack capacity exceeded");
        if status == 1 {
            self.state = next;
            self.shape = shape;
        }
        Ok(status == 1)
    }

    pub fn balanced(&self) -> bool {
        self.shape == Shape::default()
    }
}
