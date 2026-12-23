//! Incremental semantic events for a conservative subset of Rust. Re-lex
//! the unfinished statement, never interpret raw model pieces as identifiers.
use super::*;
use crate::model::cohere::schema::semantic::{
    Catalog, DeviceStack, Env, Op, Op::*, Symbol, SymbolProvider, Type,
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RustSemantics {
    #[default]
    Off,
    Cpu,
    Cuda,
}

impl RustGrammar {
    /// Enable incremental checks for simple declarations and direct calls.
    pub fn with_semantics(mut self, mode: RustSemantics) -> Self {
        self.mode = mode;
        self
    }

    /// Provide Rust values in namespace "value". Use an open index unless
    /// missing names should be rejected. The snapshot must remain stable.
    pub fn with_symbols(mut self, provider: Arc<dyn SymbolProvider + Send + Sync>) -> Self {
        self.provider = Some(provider);
        self
    }

    pub(in crate::model::cohere) fn cursor(&self, device: &Device) -> Result<Cursor> {
        let stack = match self.mode {
            RustSemantics::Off => None,
            RustSemantics::Cpu => Some(Stack::Cpu(Env::default())),
            RustSemantics::Cuda => Some(Stack::Gpu(DeviceStack::new(device, 512)?)),
        };
        Ok(Cursor {
            stack,
            provider: self
                .provider
                .clone()
                .unwrap_or_else(|| Arc::new(Catalog::default())),
            ..Default::default()
        })
    }
}

enum Stack {
    Cpu(Env),
    Gpu(DeviceStack),
}

pub(in crate::model::cohere) struct Cursor {
    stack: Option<Stack>,
    provider: Arc<dyn SymbolProvider + Send + Sync>,
    offset: usize,
    depth: usize,
    pub(in crate::model::cohere) batches: usize,
    pub(in crate::model::cohere) checks: usize,
}

impl Default for Cursor {
    fn default() -> Self {
        Self {
            stack: None,
            provider: Arc::new(Catalog::default()),
            offset: 0,
            depth: 0,
            batches: 0,
            checks: 0,
        }
    }
}

fn symbol(s: &str) -> Symbol {
    Symbol::new("value", s)
}
pub(super) const PRIMITIVES: &[&str] = &[
    "bool", "char", "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128",
    "usize", "f32", "f64",
];
pub(super) fn primitive(s: &str) -> Type {
    if PRIMITIVES.contains(&s) {
        Type::Named(s.into())
    } else {
        Type::Unknown
    }
}
pub(super) fn ident(s: &str) -> bool {
    s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}
fn atom(s: &str) -> Op {
    match s {
        "true" | "false" => Push(primitive("bool")),
        _ if s.starts_with(char::is_numeric) => {
            // Unsuffixed numbers are polymorphic. Hex digits may include f.
            let suffix = s.trim_start_matches(|c: char| c.is_ascii_digit() || c == '_');
            Push(primitive(suffix))
        }
        _ if ident(s) => Resolve(symbol(s)),
        _ => Push(Type::Unknown),
    }
}

fn expression(words: &[&str], ops: &mut Vec<Op>) {
    match words {
        [one] => ops.push(atom(one)),
        [owner, ".", field] if ident(owner) && ident(field) => {
            ops.extend([Resolve(symbol(owner)), Member((*field).into())]);
        }
        [callee, "(", args @ .., ")"]
            if ident(callee)
                && args
                    .iter()
                    .enumerate()
                    .all(|(i, t)| if i % 2 == 0 { *t != "," } else { *t == "," }) =>
        {
            ops.extend([Resolve(symbol(callee)), BeginCall]);
            for arg in args.iter().step_by(2) {
                ops.extend([atom(arg), Argument]);
            }
            ops.push(EndCall);
        }
        _ => ops.push(Push(Type::Unknown)),
    }
}

fn statement(words: &[&str], ops: &mut Vec<Op>) {
    let ["let", rest @ ..] = words else {
        match words {
            ["return", rhs @ ..] if !rhs.is_empty() => {
                expression(rhs, ops);
                ops.push(Check);
            }
            [_, "(", .., ")"] => {
                expression(words, ops);
                ops.extend([Expect(Type::Unknown), Check, EndExpect]);
            }
            _ => {}
        }
        return;
    };
    let rest = rest.strip_prefix(&["mut"]).unwrap_or(rest);
    let (key, ty, rhs) = match rest {
        [key, ":", ty, "=", rhs @ ..] => (*key, primitive(ty), rhs),
        [key, "=", rhs @ ..] => (*key, Type::Unknown, rhs),
        _ => return,
    };
    if !ident(key) {
        return;
    }
    // Resolve the initializer before introducing a shadowing name.
    expression(rhs, ops);
    if ty != Type::Unknown {
        ops.extend([Expect(ty.clone()), Check, EndExpect, Push(ty)]);
    }
    ops.push(Bind(symbol(key)));
}

fn enter(words: &[&str], ops: &mut Vec<Op>) {
    // A simple function signature is visible to later direct calls.
    let words = words.strip_prefix(&["pub"]).unwrap_or(words);
    let ["fn", name, "(", rest @ ..] = words else {
        ops.extend([EnterScope, Expect(Type::Unknown)]);
        return;
    };
    let Some(end) = rest.iter().position(|s| *s == ")") else {
        ops.extend([EnterScope, Expect(Type::Unknown)]);
        return;
    };
    let mut params = vec![];
    let mut bindings = vec![];
    for param in rest[..end].split(|s| *s == ",") {
        if param.is_empty() {
            continue;
        }
        let param = param.strip_prefix(&["mut"]).unwrap_or(param);
        let [key, ":", ty @ ..] = param else {
            ops.extend([EnterScope, Expect(Type::Unknown)]);
            return;
        };
        if !ident(key) {
            ops.extend([EnterScope, Expect(Type::Unknown)]);
            return;
        }
        let ty = match ty {
            [ty] => primitive(ty),
            ["&", _] => Type::Unknown,
            _ => {
                ops.extend([EnterScope, Expect(Type::Unknown)]);
                return;
            }
        };
        params.push(ty.clone());
        bindings.extend([Push(ty), Bind(symbol(key))]);
    }
    let result = match &rest[end + 1..] {
        ["-", ">", ty] => primitive(ty),
        _ => Type::Unknown,
    };
    ops.extend([
        Push(Type::Function {
            params,
            result: Box::new(result.clone()),
        }),
        Bind(symbol(name)),
        EnterScope,
        Expect(result),
    ]);
    ops.extend(bindings);
}

impl Cursor {
    pub(in crate::model::cohere) fn enabled(&self) -> bool {
        self.stack.is_some()
    }

    // Apply a whole candidate transaction. A single token may open a scope,
    // declare several variables and close it again.
    pub(super) fn advance(&mut self, bytes: &[u8], piece: &[u8]) -> Result<bool> {
        let Some(stack) = &mut self.stack else {
            return Ok(true);
        };
        if !piece.iter().any(|b| matches!(b, b';' | b'{' | b'}')) {
            return Ok(true);
        }
        let tail = &bytes[self.offset..];
        let text = match std::str::from_utf8(tail) {
            Ok(s) => s,
            Err(e) => std::str::from_utf8(&tail[..e.valid_up_to()])?,
        };
        let lex = LexedStr::new(EDITION, text);
        let mut consumed = 0;
        let mut depth = self.depth;
        let mut groups = 0usize;
        let mut words = vec![];
        let mut ops = vec![];
        for i in 0..lex.len() {
            if lex.kind(i).is_trivia() {
                continue;
            }
            let token = lex.text(i);
            // Token trees and grouped expressions are opaque. A delimiter
            // inside a literal or comment is never an event.
            match lex.kind(i) {
                L_PAREN | L_BRACK => groups += 1,
                L_CURLY
                    if groups > 0
                        || words.last() == Some(&"!")
                        || words.starts_with(&["macro_rules", "!"]) =>
                {
                    groups += 1
                }
                R_PAREN | R_BRACK | R_CURLY if groups > 0 => {
                    groups -= 1;
                    if groups == 0 && lex.kind(i) == R_CURLY {
                        // An opaque macro body may end a statement without a semicolon.
                        words.clear();
                        continue;
                    }
                }
                L_CURLY | R_CURLY | SEMICOLON if groups == 0 => {
                    if self.offset == 0 && consumed == 0 {
                        ops.push(EnterScope);
                    }
                    match lex.kind(i) {
                        L_CURLY => {
                            enter(&words, &mut ops);
                            depth += 1;
                        }
                        R_CURLY => {
                            ensure!(depth > 0, "Rust semantic scope underflow");
                            depth -= 1;
                            if !words.is_empty() {
                                let rhs = words.strip_prefix(&["return"]).unwrap_or(&words);
                                expression(rhs, &mut ops);
                                ops.push(Check);
                            }
                            ops.extend([EndExpect, LeaveScope]);
                        }
                        _ if depth > 0 => statement(&words, &mut ops),
                        _ => (),
                    }
                    consumed = lex.text_start(i + 1);
                    words.clear();
                    continue;
                }
                _ => (),
            }
            words.push(token);
        }
        if !ops.is_empty() {
            self.batches += 1;
            self.checks += ops
                .iter()
                .filter(|op| matches!(op, Check | Argument | EndCall | Resolve(_) | Member(_)))
                .count();
            let valid = match stack {
                Stack::Cpu(env) => {
                    let mut trial = env.clone();
                    if !trial.apply_all(&ops, &*self.provider) {
                        false
                    } else {
                        *env = trial;
                        true
                    }
                }
                Stack::Gpu(device) => device.apply(&ops, &*self.provider)?,
            };
            if !valid {
                return Ok(false);
            }
        }
        self.depth = depth;
        self.offset += consumed;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exercise(stack: Stack, chunk: usize) -> Result<()> {
        let mut cursor = Cursor {
            stack: Some(stack),
            ..Default::default()
        };
        let mut source = vec![];
        let mut push = |piece: &[u8]| -> Result<bool> {
            let n = source.len();
            source.extend_from_slice(piece);
            let accepted = cursor.advance(&source, piece)?;
            if !accepted {
                source.truncate(n);
            }
            Ok(accepted)
        };
        let prefix = "fn test(x: u32) -> bool { true } fn f(x: u32) { /* { ; */ let s = r#\"};\"#; trace!{let bad: bool=1u32;} let ok: bool = test(x);";
        for part in prefix.as_bytes().chunks(chunk) {
            assert!(push(part)?);
        }
        assert!(!push(b"let bad: u32 = ok;")?);
        assert!(!push(b"let bad = test(false);")?);
        assert!(!push(b"let bad = test(x, x);")?);
        // Reject a piece containing two statements without leaking the first binding.
        assert!(!push(b"let x = false; let bad: bool = 2u32;")?);
        assert!(push(
            b"let a: u32=x; { let x = false; let b: bool=x; } let c: u32=x;"
        )?);
        assert!(push(b"let x: u32 = x; let a = unresolved(); }")?);
        assert!(!push(b"fn g() -> bool { 42u32 }")?);
        assert!(!push(b"fn g() -> u32 { return false; }")?);
        assert!(push(b"fn g() -> bool { true }")?);
        assert_eq!(cursor.depth, 0);
        Ok(())
    }

    #[test]
    fn incremental_checks() -> Result<()> {
        for n in [1, 2, 7, 1024] {
            exercise(Stack::Cpu(Env::default()), n)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn rust_gpu_checks() -> Result<()> {
        exercise(Stack::Gpu(DeviceStack::new(&Device::cuda(0), 128)?), 3)
    }
}

#[cfg(test)]
mod selection {
    use super::*;

    fn fallback(stack: Stack) -> Result<()> {
        let mut catalog = Catalog::default();
        catalog.insert(symbol("options"), Type::Named("Options".into()));
        catalog.insert(Symbol::member("Options", "enabled"), primitive("bool"));
        let mut cursor = Cursor {
            stack: Some(stack),
            provider: Arc::new(catalog),
            ..Default::default()
        };
        let grammar = RustGrammar {
            references: None,
            mode: RustSemantics::Off,
            provider: None,
            bytes: HashMap::from([
                (0, b"fn f() { let n: u32 = options.enabled;".to_vec()),
                (1, b"fn f() { let n: u32 = 7u32;".to_vec()),
                (2, b" let ok: bool = options.enabled; }".to_vec()),
            ]),
            stops: HashSet::from([3]),
        };
        let mut bytes = Vec::new();
        let mut rejected = 0;
        let id = grammar.select(&mut cursor, &mut bytes, &mut rejected, Some(0), || {
            Ok(vec![4., 3., 2., 1.])
        })?;
        assert_eq!(id, Some(1));
        assert_eq!(rejected, 1);
        assert_eq!(cursor.depth, 1);
        assert_eq!(
            grammar.select(&mut cursor, &mut bytes, &mut rejected, Some(2), || panic!(
                "unnecessary readback"
            ))?,
            Some(2)
        );
        assert_eq!(cursor.depth, 0);
        assert_eq!(
            bytes,
            b"fn f() { let n: u32 = 7u32; let ok: bool = options.enabled; }"
        );
        Ok(())
    }
    #[test]
    fn semantic_retry() -> Result<()> {
        fallback(Stack::Cpu(Env::default()))
    }
    #[test]
    #[ignore = "requires CUDA"]
    fn gpu_semantic_retry() -> Result<()> {
        fallback(Stack::Gpu(DeviceStack::new(&Device::cuda(0), 32)?))
    }
}
