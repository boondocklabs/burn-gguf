use anyhow::{Result, ensure};
use std::{collections::BTreeMap, sync::Arc};

/// The adapter owns namespace and nominal type spelling.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Symbol {
    pub namespace: String,
    pub name: String,
    pub owner: Option<String>,
}

impl Symbol {
    pub fn new(namespace: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            namespace: namespace.into(),
            name: name.into(),
            owner: None,
        }
    }
    pub fn member(owner: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            owner: Some(owner.into()),
            ..Self::new("member", name)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    Unknown,
    Named(String),
    Function {
        params: Vec<Type>,
        result: Box<Type>,
    },
}

/// Negative knowledge only. Leave user-defined types and trait impls
/// to the provider/compiler instead of assuming a closed trait universe.
#[derive(Clone, Debug)]
pub enum TraitBound {
    Copy,
    Eq,
    Ord,
    Hash,
    PartialEq(Type),
}

impl TraitBound {
    pub fn permits(&self, ty: &Type) -> bool {
        let Type::Named(name) = ty else { return true };
        let n = name.as_str();
        match self {
            Self::Copy => !matches!(n, "String" | "Vec" | "Box") && !n.starts_with("&mut "),
            Self::Eq | Self::Ord | Self::Hash => !matches!(n, "f32" | "f64"),
            Self::PartialEq(Type::Named(other)) => {
                let scalar = |s: &str| {
                    matches!(
                        s,
                        "bool"
                            | "char"
                            | "i8"
                            | "i16"
                            | "i32"
                            | "i64"
                            | "i128"
                            | "isize"
                            | "u8"
                            | "u16"
                            | "u32"
                            | "u64"
                            | "u128"
                            | "usize"
                            | "f32"
                            | "f64"
                    )
                };
                let text = |s: &str| matches!(s, "String" | "&String" | "&str");
                let m = other.as_str();
                if scalar(n) && scalar(m) {
                    return n == m;
                }
                !((scalar(n) && text(m))
                    || (scalar(m) && text(n))
                    || matches!((n, m), ("String", "&String") | ("&String", "String")))
            }
            Self::PartialEq(_) => true,
        }
    }
}

impl Type {
    pub(super) fn accepts_value(&self, other: &Self) -> bool {
        self.accepts(other)
            || matches!((self,other),(Self::Named(a),Self::Named(b)) if a=="&str" && b=="&String")
    }

    pub(super) fn accepts(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Unknown, _) | (_, Self::Unknown) => true,
            (
                Self::Function {
                    params: a,
                    result: x,
                },
                Self::Function {
                    params: b,
                    result: y,
                },
            ) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.accepts(b)) && x.accepts(y),
            _ => self == other,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lookup {
    Found(Type),
    /// Conclusive absence in this provider.
    Missing,
    /// Incomplete information must keep a candidate eligible.
    Unknown,
}

/// A snapshot must give stable answers throughout a bind. Consulted on CPU
/// after lexical lookup. A provider can delegate to another provider on Missing.
pub trait SymbolProvider {
    fn lookup(&self, key: &Symbol) -> Lookup;

    /// Exhaustive list of unqualified names, or None for partial indexes.
    fn names(&self, _namespace: &str) -> Option<Vec<String>> {
        None
    }
}

/// Highest priority first. Unknown can hide a lower binding and therefore
/// stops lookup. Only a definitive miss permits consulting the next layer.
pub struct Providers<'a>(pub &'a [&'a dyn SymbolProvider]);

impl SymbolProvider for Providers<'_> {
    fn lookup(&self, key: &Symbol) -> Lookup {
        for source in self.0 {
            match source.lookup(key) {
                Lookup::Missing => continue,
                result => return result,
            }
        }
        Lookup::Missing
    }
    fn names(&self, namespace: &str) -> Option<Vec<String>> {
        let mut names = Vec::new();
        for source in self.0 {
            names.extend(source.names(namespace)?);
        }
        names.sort();
        names.dedup();
        Some(names)
    }
}

/// In-memory provider. Defaults to open-world lookup.
#[derive(Default)]
pub struct Catalog {
    symbols: BTreeMap<Symbol, Type>,
    closed: bool,
}

impl Catalog {
    pub fn closed() -> Self {
        Self {
            closed: true,
            ..Self::default()
        }
    }
    pub fn insert(&mut self, key: Symbol, ty: Type) {
        self.symbols.insert(key, ty);
    }
}

impl SymbolProvider for Catalog {
    fn names(&self, namespace: &str) -> Option<Vec<String>> {
        self.closed.then(|| {
            self.symbols
                .keys()
                .filter(|k| k.owner.is_none() && k.namespace == namespace)
                .map(|k| k.name.clone())
                .collect()
        })
    }

    fn lookup(&self, key: &Symbol) -> Lookup {
        match self.symbols.get(key) {
            Some(ty) => Lookup::Found(ty.clone()),
            None if self.closed => Lookup::Missing,
            None => Lookup::Unknown,
        }
    }
}

/// Edge programs run in order, including on single-successor and terminal
/// edges. Put name operations at the end of a complete spelling.
#[derive(Clone, Debug)]
pub enum Op {
    EnterScope,
    LeaveScope,
    Push(Type),
    /// Consume a value type to bind the name in the current scope.
    Bind(Symbol),
    /// Push the nearest visible binding's type.
    Resolve(Symbol),
    /// Replace a receiver with the type of its named member.
    Member(String),
    Expect(Type),
    /// Consume a value and check against the current expectation.
    Check,
    EndExpect,
    /// Check a bound on the top value without consuming it.
    Require(TraitBound),
    /// Consume two operands and check their PartialEq obligation.
    Compare,
    /// Consume a callable and start checking positional arguments.
    BeginCall,
    Argument,
    /// Validate arity and push the return type.
    EndCall,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Shape {
    scopes: usize,
    values: usize,
    expected: usize,
    calls: usize,
}

impl Shape {
    pub(super) fn apply(&mut self, op: &Op) -> Result<()> {
        use Op::*;
        fn pop(n: &mut usize) -> Result<()> {
            ensure!(*n > 0, "semantic stack underflow");
            *n -= 1;
            Ok(())
        }
        match op {
            EnterScope => self.scopes += 1,
            LeaveScope => pop(&mut self.scopes)?,
            Push(_) | Resolve(_) => self.values += 1,
            Bind(_) => {
                ensure!(self.scopes > 0, "binding outside scope");
                pop(&mut self.values)?;
            }
            Require(_) => ensure!(self.values > 0, "missing trait receiver"),
            Compare => {
                pop(&mut self.values)?;
                pop(&mut self.values)?;
            }
            Member(_) => ensure!(self.values > 0, "missing receiver"),
            Expect(_) => self.expected += 1,
            Check => {
                ensure!(self.expected > 0, "missing expectation");
                pop(&mut self.values)?;
            }
            EndExpect => pop(&mut self.expected)?,
            BeginCall => {
                pop(&mut self.values)?;
                self.calls += 1;
            }
            Argument => {
                ensure!(self.calls > 0, "argument outside call");
                pop(&mut self.values)?;
            }
            EndCall => {
                pop(&mut self.calls)?;
                self.values += 1;
            }
        }
        Ok(())
    }
}

// Copy on write. Every trial starts with the same immutable parent. Only
// stacks touched by an instruction need a private version.
type Scope = Arc<BTreeMap<Symbol, Type>>;
#[derive(Clone, Default, PartialEq, Eq, Hash)]
pub(in crate::model::cohere::schema) struct Env {
    scopes: Arc<Vec<Scope>>,
    values: Arc<Vec<Type>>,
    expected: Arc<Vec<Type>>,
    calls: Arc<Vec<(Type, usize)>>,
}

impl Env {
    fn lookup(&self, key: &Symbol, provider: &mut impl FnMut(&Symbol) -> Lookup) -> Option<Type> {
        for scope in self.scopes.iter().rev() {
            if let Some(ty) = scope.get(key) {
                return Some(ty.clone());
            }
        }
        match provider(key) {
            Lookup::Found(ty) => Some(ty),
            Lookup::Unknown => Some(Type::Unknown),
            Lookup::Missing => None,
        }
    }

    // Shape validation proves every stack access before interpretation.
    pub(super) fn apply(&mut self, op: &Op, provider: &mut impl FnMut(&Symbol) -> Lookup) -> bool {
        use Op::*;
        match op {
            EnterScope => Arc::make_mut(&mut self.scopes).push(Scope::default()),
            LeaveScope => {
                Arc::make_mut(&mut self.scopes).pop();
            }
            Push(ty) => Arc::make_mut(&mut self.values).push(ty.clone()),
            Bind(key) => {
                let ty = Arc::make_mut(&mut self.values).pop().unwrap();
                let scopes = Arc::make_mut(&mut self.scopes);
                Arc::make_mut(scopes.last_mut().unwrap()).insert(key.clone(), ty);
            }
            Resolve(key) => {
                let Some(ty) = self.lookup(key, provider) else {
                    return false;
                };
                Arc::make_mut(&mut self.values).push(ty);
            }
            Member(name) => {
                let ty = match Arc::make_mut(&mut self.values).pop().unwrap() {
                    Type::Named(owner) => {
                        let Some(ty) = self.lookup(&Symbol::member(owner, name), provider) else {
                            return false;
                        };
                        ty
                    }
                    _ => Type::Unknown,
                };
                Arc::make_mut(&mut self.values).push(ty);
            }
            Require(bound) => return bound.permits(self.values.last().unwrap()),
            Compare => {
                let stack = Arc::make_mut(&mut self.values);
                let rhs = stack.pop().unwrap();
                return TraitBound::PartialEq(rhs).permits(&stack.pop().unwrap());
            }
            Expect(ty) => Arc::make_mut(&mut self.expected).push(ty.clone()),
            Check => {
                return self
                    .expected
                    .last()
                    .unwrap()
                    .accepts_value(&Arc::make_mut(&mut self.values).pop().unwrap());
            }
            EndExpect => {
                Arc::make_mut(&mut self.expected).pop();
            }
            BeginCall => {
                let ty = Arc::make_mut(&mut self.values).pop().unwrap();
                if matches!(ty, Type::Named(_)) {
                    return false;
                }
                Arc::make_mut(&mut self.calls).push((ty, 0));
            }
            Argument => {
                let arg = Arc::make_mut(&mut self.values).pop().unwrap();
                let (sig, i) = Arc::make_mut(&mut self.calls).last_mut().unwrap();
                if let Type::Function { params, .. } = sig
                    && !params.get(*i).is_some_and(|p| p.accepts_value(&arg))
                {
                    return false;
                }
                *i += 1;
            }
            EndCall => {
                let (sig, n) = Arc::make_mut(&mut self.calls).pop().unwrap();
                let ty = if let Type::Function { params, result } = sig {
                    if n != params.len() {
                        return false;
                    }
                    *result
                } else {
                    Type::Unknown
                };
                Arc::make_mut(&mut self.values).push(ty);
            }
        }
        true
    }
}
