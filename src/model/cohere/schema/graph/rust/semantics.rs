//! Incremental semantic events for a conservative subset of Rust. Re-lex
//! the unfinished statement, never interpret raw model pieces as identifiers.
use super::*;
use crate::model::cohere::schema::semantic::{
    Catalog, DeviceStack, Env, Op, Op::*, Symbol, SymbolProvider, TraitBound, Type,
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RustSemantics {
    #[default]
    Off,
    #[cfg(test)]
    Unconstrained,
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
            #[cfg(test)]
            RustSemantics::Unconstrained => None,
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
    imports: imports::Imports,
    derives: Vec<TraitBound>,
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
            imports: Default::default(),
            derives: vec![],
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
fn annotated(words: &[&str]) -> Type {
    match words {
        ["String"] => Type::Named("String".into()),
        ["&", name @ ("String" | "str")] => Type::Named(format!("&{name}")),
        [one] => primitive(one),
        _ => Type::Unknown,
    }
}

fn atom(s: &str) -> Op {
    match s {
        _ if s.starts_with('"') => Push(Type::Named("&str".into())),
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

// Translate only complete expressions. An unsupported construct (e.g.
// a turbofish or closure) must not leave a partial call on either stack.
fn expression(words: &[&str], ops: &mut Vec<Op>) {
    let (borrow, value) = match words {
        ["&", tail @ ..] => (true, tail),
        _ => (false, words),
    };
    // Leave method chains and compound expressions to the general parser.
    let constructor = match value {
        ["format", "!", "(", args @ .., ")"]
        | ["String", ":", ":", "new" | "from", "(", args @ .., ")"] => {
            args.iter().try_fold(0usize, |depth, token| match *token {
                "(" => Some(depth + 1),
                ")" => depth.checked_sub(1),
                _ => Some(depth),
            }) == Some(0)
        }
        _ => false,
    };
    if constructor {
        ops.push(Push(Type::Named(
            if borrow { "&String" } else { "String" }.into(),
        )));
        return;
    }
    let mark = ops.len();
    let mut rest = words;
    if !logical(&mut rest, ops, 32) || !rest.is_empty() {
        ops.truncate(mark);
        ops.push(Push(Type::Unknown));
    }
}

fn logical(rest: &mut &[&str], ops: &mut Vec<Op>, depth: usize) -> bool {
    if depth == 0 || !comparison(rest, ops, depth) {
        return false;
    }
    // Both logical operators have the same operand and result constraints.
    while let ["&", "&", tail @ ..] | ["|", "|", tail @ ..] = *rest {
        *rest = tail;
        ops.extend([Expect(primitive("bool")), Check]);
        if !comparison(rest, ops, depth) {
            return false;
        }
        ops.extend([Check, EndExpect, Push(primitive("bool"))]);
    }
    true
}

fn comparison(rest: &mut &[&str], ops: &mut Vec<Op>, depth: usize) -> bool {
    if !primary(rest, ops, depth) {
        return false;
    }
    let (["=" | "!" | "<" | ">", "=", tail @ ..] | ["<" | ">", tail @ ..]) = *rest else {
        return true;
    };
    *rest = tail;
    // Reject only known incompatible pairs, allowing heterogeneous comparisons.
    if !primary(rest, ops, depth) {
        return false;
    }
    ops.extend([Compare, Push(primitive("bool"))]);
    true
}

fn primary(rest: &mut &[&str], ops: &mut Vec<Op>, depth: usize) -> bool {
    match *rest {
        ["(", tail @ ..] => {
            *rest = tail;
            if !logical(rest, ops, depth - 1) {
                return false;
            }
            let [")", tail @ ..] = *rest else {
                return false;
            };
            *rest = tail;
        }
        [first, ":", ":", second, tail @ ..] if ident(first) && ident(second) => {
            let mut namespace = first.to_string();
            let mut name = *second;
            *rest = tail;
            while let [":", ":", next, tail @ ..] = *rest {
                if !ident(next) {
                    return false;
                }
                namespace.push_str("::");
                namespace.push_str(name);
                name = next;
                *rest = tail;
            }
            ops.push(Resolve(Symbol::new(namespace, name)));
        }
        [one, tail @ ..]
            if ident(one) || one.starts_with(char::is_numeric) || one.starts_with(['"', '\'']) =>
        {
            ops.push(atom(one));
            *rest = tail;
        }
        _ => return false,
    }
    loop {
        match *rest {
            [".", field, tail @ ..] if ident(field) && *field != "await" => {
                ops.push(Member((*field).into()));
                *rest = tail;
            }
            ["(", tail @ ..] => {
                *rest = tail;
                ops.push(BeginCall);
                while !rest.starts_with(&[")"]) {
                    if !logical(rest, ops, depth - 1) {
                        return false;
                    }
                    ops.push(Argument);
                    let [",", tail @ ..] = *rest else { break };
                    *rest = tail;
                }
                let [")", tail @ ..] = *rest else {
                    return false;
                };
                *rest = tail;
                ops.push(EndCall);
            }
            _ => return true,
        }
    }
}

fn statement(words: &[&str], ops: &mut Vec<Op>) {
    let ["let", rest @ ..] = words else {
        match words {
            ["return", rhs @ ..] if !rhs.is_empty() => {
                expression(rhs, ops);
                ops.push(Check);
            }
            [_, .., ")"] => {
                expression(words, ops);
                ops.extend([Expect(Type::Unknown), Check, EndExpect]);
            }
            _ => {}
        }
        return;
    };
    let rest = rest.strip_prefix(&["mut"]).unwrap_or(rest);
    let (key, ty, rhs) = match rest {
        [key, ":", ty, "=", rhs @ ..] => (*key, annotated(&[ty]), rhs),
        [key, ":", "&", ty, "=", rhs @ ..] => (*key, annotated(&["&", ty]), rhs),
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

// Only recognize plain named structs. Generic bounds, cfg-dependent
// fields and nested type expressions remain the compiler's responsibility.
fn derive_bounds(words: &[&str]) -> Vec<TraitBound> {
    let [attrs @ .., "struct", _] = words else {
        return vec![];
    };
    let mut bounds = vec![];
    for (i, part) in attrs.windows(4).enumerate() {
        if part != ["#", "[", "derive", "("] {
            continue;
        }
        for name in attrs[i + 4..].iter().take_while(|t| **t != ")") {
            match *name {
                "Copy" => bounds.push(TraitBound::Copy),
                "Eq" => bounds.push(TraitBound::Eq),
                "Hash" => bounds.push(TraitBound::Hash),
                "Ord" => bounds.push(TraitBound::Ord),
                _ => (),
            }
        }
    }
    bounds
}

fn check_fields(words: &[&str], bounds: &[TraitBound], ops: &mut Vec<Op>) {
    for field in words.split(|t| *t == ",") {
        let field = field.strip_prefix(&["pub"]).unwrap_or(field);
        let [_, ":", ty @ ..] = field else { continue };
        let field_ty = match ty {
            [name @ ("Vec" | "Box"), "<", .., ">"] => Type::Named((*name).into()),
            _ => annotated(ty),
        };
        if field_ty == Type::Unknown {
            continue;
        }
        ops.push(Push(field_ty));
        ops.extend(bounds.iter().cloned().map(Require));
        ops.extend([Expect(Type::Unknown), Check, EndExpect]);
    }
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
            [_] | ["&", _] => annotated(ty),
            _ => {
                ops.extend([EnterScope, Expect(Type::Unknown)]);
                return;
            }
        };
        params.push(ty.clone());
        bindings.extend([Push(ty), Bind(symbol(key))]);
    }
    let result = match &rest[end + 1..] {
        ["-", ">", ty @ ..] => annotated(ty),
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
        let mut imports = self.imports.clone();
        let mut derives = self.derives.clone();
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
                        || imports::is_use(&words)
                        || words.last() == Some(&"!")
                        || words.starts_with(&["macro_rules", "!"]) =>
                {
                    groups += 1
                }
                R_PAREN | R_BRACK | R_CURLY if groups > 0 => {
                    groups -= 1;
                    if groups == 0 && lex.kind(i) == R_CURLY && !imports::is_use(&words) {
                        // An opaque macro body may end a statement without a semicolon.
                        words.clear();
                        continue;
                    }
                }
                L_CURLY | R_CURLY | SEMICOLON if groups == 0 => {
                    if self.offset == 0 && consumed == 0 {
                        ops.push(EnterScope);
                    }
                    let mark = ops.len();
                    match lex.kind(i) {
                        L_CURLY => {
                            derives = derive_bounds(&words);
                            imports.enter();
                            enter(&words, &mut ops);
                            depth += 1;
                        }
                        R_CURLY => {
                            ensure!(depth > 0, "Rust semantic scope underflow");
                            depth -= 1;
                            if !derives.is_empty() {
                                check_fields(&words, &derives, &mut ops);
                                derives.clear();
                            } else if !words.is_empty() {
                                let rhs = words.strip_prefix(&["return"]).unwrap_or(&words);
                                expression(rhs, &mut ops);
                                ops.push(Check);
                            }
                            ops.extend([EndExpect, LeaveScope]);
                        }
                        SEMICOLON if imports::is_use(&words) => {
                            for (alias, path) in imports.record(&words) {
                                if let Some((ns, name)) = path.rsplit_once("::")
                                    && let crate::model::cohere::schema::semantic::Lookup::Found(t) =
                                        self.provider.lookup(&Symbol::new(ns, name))
                                {
                                    ops.extend([Push(t), Bind(symbol(&alias))]);
                                }
                            }
                        }
                        _ if depth > 0 => statement(&words, &mut ops),
                        _ => (),
                    }
                    for op in &mut ops[mark..] {
                        if let Resolve(key) = op
                            && key.namespace != "value"
                        {
                            key.namespace = imports.resolve(&key.namespace);
                        }
                    }
                    if lex.kind(i) == R_CURLY {
                        imports.leave();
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
                .filter(|op| {
                    matches!(
                        op,
                        Check | Compare | Require(_) | Argument | EndCall | Resolve(_) | Member(_)
                    )
                })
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
        self.imports = imports;
        self.derives = derives;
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
        assert!(push(b"let yes:bool = (test((x)) && ok) || (x > 0);")?);
        assert!(!push(b"let bad:u32 = x == 1u32;")?);
        assert!(!push(b"let bad = ok && x;")?);
        assert!(!push(b"let bad = test(test(x));")?);
        assert!(!push(b"let bad = test((x != 2u32));")?);
        assert!(push(b"let unknown = test(custom::<A,B>(x));")?);
        assert!(push(br#"let owned = format!("hi"); let borrowed = &format!("hi"); let view: &str = borrowed; let equal = owned == "hi";"#)?);
        assert!(!push(b"let mismatch = owned == borrowed;")?);
        assert!(!push(b"let mismatch: String = view;")?);
        assert!(!push(b"let bad = true == 1u32;")?);
        // Reject a piece containing two statements without leaking the first binding.
        assert!(!push(b"let x = false; let bad: bool = 2u32;")?);
        assert!(push(
            b"let a: u32=x; { let x = false; let b: bool=x; } let c: u32=x;"
        )?);
        assert!(push(b"let x: u32 = x; let a = unresolved(); }")?);
        assert!(!push(b"fn g() -> bool { 42u32 }")?);
        assert!(!push(b"fn g() -> u32 { return false; }")?);
        assert!(push(b"fn g() -> bool { true }")?);
        assert!(!push(
            b"#[derive(Debug, Clone, Copy)] struct A { name:String }"
        )?);
        assert!(!push(b"#[derive(PartialEq, Eq)] struct A { x:f64 }")?);
        assert!(push(b"#[derive(Clone, Copy)] struct A {")?);
        assert!(!push(b"name: String }")?);
        assert!(push(b"x:u32, flag:bool }")?);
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
        catalog.insert(
            Symbol::member("Options", "read"),
            Type::Function {
                params: vec![primitive("bool")],
                result: Box::new(Type::Named("Options".into())),
            },
        );
        catalog.insert(
            Symbol::new("dep::math", "test"),
            Type::Function {
                params: vec![primitive("u32")],
                result: Box::new(primitive("bool")),
            },
        );
        catalog.insert(Symbol::new("dep::math", "N"), primitive("u32"));
        let mut chain = Cursor {
            stack: Some(stack),
            provider: Arc::new(catalog),
            ..Default::default()
        };
        let wrong = b"use dep::math as m; fn f(){let x:bool=m::N;}";
        assert!(!chain.advance(wrong, wrong)?);
        assert_eq!(chain.imports.resolve("m"), "m");
        let wrong = b"use dep::math::{test as check,N};fn f(){let x=check(false);}";
        assert!(!chain.advance(wrong, wrong)?);
        let wrong = b"use dep::math::N as number; fn f(){let x:bool=number;}";
        assert!(!chain.advance(wrong, wrong)?);
        let wrong = b"fn f(){ let x = dep::math::test(false); }";
        assert!(!chain.advance(wrong, wrong)?);
        let wrong = b"fn f(){ let x: bool = options.read(7u32).enabled; }";
        assert!(!chain.advance(wrong, wrong)?);
        let right = b"use dep::math::{self as m, test as check};fn f(){let x:bool=options.read(check(m::N)).enabled;}";
        assert!(chain.advance(right, right)?);
        let mut cursor = Cursor {
            stack: chain.stack.take(),
            provider: chain.provider,
            ..Default::default()
        };
        let grammar = RustGrammar {
            references: vec![],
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
