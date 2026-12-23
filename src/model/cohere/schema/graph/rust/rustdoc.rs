//! Open-world lookup from local rustdoc HTML. Load selected modules once,
//! outside decoding. Never run Cargo, build scripts or rustdoc on lookup.
use super::semantics::{ident, primitive};
use crate::model::cohere::schema::semantic::{Catalog, Lookup, Symbol, SymbolProvider, Type};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

pub struct RustdocSymbols {
    roots: HashMap<String, PathBuf>,
    catalog: Catalog,
    constants: HashMap<String, Vec<String>>,
}

impl RustdocSymbols {
    /// Pass the output of rustc --print sysroot for the generation target.
    pub fn new(sysroot: &Path) -> Self {
        let html = sysroot.join("share/doc/rust/html");
        Self {
            roots: ["std", "core", "alloc"]
                .into_iter()
                .map(|s| (s.to_owned(), html.join(s)))
                .collect(),
            catalog: Catalog::default(),
            constants: Default::default(),
        }
    }

    /// Resolve normal direct dependencies of the selected package from
    /// cargo metadata --format-version 1, including dependency renames.
    /// doc must contain fresh cargo doc output for the same feature set.
    pub fn with_dependencies(
        mut self,
        metadata: &Value,
        package: &str,
        doc: &Path,
    ) -> Result<Self> {
        let packages = metadata["packages"]
            .as_array()
            .context("missing Cargo packages")?;
        let mut matches = packages.iter().filter(|p| {
            p["name"] == package
                && metadata["workspace_members"]
                    .as_array()
                    .is_some_and(|ids| ids.contains(&p["id"]))
        });
        let root = matches.next().context("missing workspace package")?;
        ensure!(matches.next().is_none(), "ambiguous workspace package");
        let deps = metadata["resolve"]["nodes"]
            .as_array()
            .context("expected resolved Cargo metadata")?
            .iter()
            .find(|p| p["id"] == root["id"])
            .and_then(|p| p["deps"].as_array())
            .context("missing resolved dependencies")?;
        for d in deps {
            if !d["dep_kinds"]
                .as_array()
                .is_some_and(|kinds| kinds.iter().any(|k| k["kind"].is_null()))
            {
                continue;
            }
            let name = d["name"].as_str().context("missing crate alias")?;
            let Some(lib) = packages
                .iter()
                .find(|p| p["id"] == d["pkg"])
                .and_then(|p| p["targets"].as_array())
                .and_then(|ts| {
                    ts.iter().find(|t| {
                        t["kind"]
                            .as_array()
                            .is_some_and(|k| k.iter().any(|v| v == "lib" || v == "rlib"))
                    })
                })
                .and_then(|t| t["name"].as_str())
            else {
                continue;
            };
            if ident(name) && ident(lib) {
                ensure!(
                    self.roots.insert(name.to_owned(), doc.join(lib)).is_none(),
                    "ambiguous crate name {name}"
                );
            }
        }
        Ok(self)
    }

    /// Index free functions and primitive constants in one public module.
    pub fn index_module(&mut self, namespace: &str) -> Result<usize> {
        ensure!(namespace.split("::").all(ident), "invalid module path");
        let mut parts = namespace.split("::");
        let mut path = self
            .roots
            .get(parts.next().unwrap())
            .context("unknown crate")?
            .clone();
        path.extend(parts);
        let tags = regex::Regex::new("<[^>]*>")?;
        let mut count = 0;
        for entry in fs::read_dir(&path)
            .with_context(|| format!("missing rustdoc module {}", path.display()))?
        {
            let entry = entry?;
            let file = entry.file_name();
            let Some((kind, name)) = file
                .to_str()
                .and_then(|s| s.strip_suffix(".html"))
                .and_then(|s| s.split_once('.'))
            else {
                continue;
            };
            if !matches!(kind, "constant" | "fn") || !ident(name) || !entry.file_type()?.is_file() {
                continue;
            }
            let html = fs::read_to_string(entry.path())?;
            if html.contains("stab unstable") {
                continue;
            }
            let Some((decl, _)) = html
                .split_once(r#"<pre class="rust item-decl">"#)
                .and_then(|(_, s)| s.split_once("</pre>"))
            else {
                continue;
            };
            let decl = tags
                .replace_all(decl, "")
                .replace("&gt;", ">")
                .replace("&lt;", "<")
                .replace("&amp;", "&");
            if let Some(ty) = signature(&decl, kind, name) {
                if kind == "constant" {
                    self.constants
                        .entry(namespace.into())
                        .or_default()
                        .push(name.into());
                }
                self.catalog.insert(Symbol::new(namespace, name), ty);
                count += 1;
            }
        }
        Ok(count)
    }

    /// Opt into exactly the documented primitive constants in this module.
    /// Other items (including functions and unsupported constants) are excluded.
    pub fn indexed_constants(&self, namespace: &str) -> Result<Catalog> {
        let names = self
            .constants
            .get(namespace)
            .context("no indexed primitive constants")?;
        self.constant_subset(
            namespace,
            &names.iter().map(String::as_str).collect::<Vec<_>>(),
        )
    }

    /// Explicit closed policy for a particular generation task. The index
    /// itself is partial and cannot prove a namespace exhaustive.
    pub fn constant_subset(&self, namespace: &str, names: &[&str]) -> Result<Catalog> {
        let mut closed = Catalog::closed();
        for &name in names {
            let key = Symbol::new(namespace, name);
            let Lookup::Found(t @ Type::Named(_)) = self.lookup(&key) else {
                anyhow::bail!("unknown primitive constant {namespace}::{name}")
            };
            closed.insert(key, t);
        }
        Ok(closed)
    }
}

impl SymbolProvider for RustdocSymbols {
    fn lookup(&self, key: &Symbol) -> Lookup {
        self.catalog.lookup(key)
    }
}

fn signature(decl: &str, kind: &str, name: &str) -> Option<Type> {
    let decl = decl.trim().strip_prefix("pub ")?;
    if kind == "constant" {
        let ty = primitive(
            decl.strip_prefix("const ")?
                .strip_prefix(name)?
                .strip_prefix(':')?
                .split_once('=')?
                .0
                .trim(),
        );
        return (ty != Type::Unknown).then_some(ty);
    }
    let decl = decl.strip_prefix("const ").unwrap_or(decl);
    let (args, result) = decl
        .strip_prefix("fn ")?
        .strip_prefix(name)?
        .strip_prefix('(')?
        .split_once(')')?;
    // Nested type syntax, generics and variadics need a richer signature
    // parser. Never guess arity from commas inside a type.
    if args.contains(['(', '<', '{', '.', '=']) {
        return None;
    }
    let params = args
        .trim()
        .trim_end_matches(',')
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| Some(primitive(s.split_once(':')?.1.trim())))
        .collect::<Option<Vec<_>>>()?;
    let result = result
        .trim()
        .strip_prefix("->")
        .map_or(Type::Unknown, |s| primitive(s.trim()));
    Some(Type::Function {
        params,
        result: Box::new(result),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn simple_signatures() {
        assert_eq!(
            signature("pub const N: u32 = 4;", "constant", "N"),
            Some(primitive("u32"))
        );
        assert_eq!(
            signature("pub fn odd(x: u32) -> bool", "fn", "odd"),
            Some(Type::Function {
                params: vec![primitive("u32")],
                result: Box::new(primitive("bool"))
            })
        );
        assert!(signature("pub fn g<T>(x: T)", "fn", "g").is_none());
        assert!(signature("pub fn g(x: (u32,u32))", "fn", "g").is_none());
    }

    #[test]
    #[ignore = "requires CUDA, installed rust-docs and Cargo docs for an alias of memchr"]
    fn rustdoc_index() -> Result<()> {
        let metadata: Value = serde_json::from_slice(&fs::read(std::env::var("NORTH_METADATA")?)?)?;
        let mut api = RustdocSymbols::new(Path::new(&std::env::var("NORTH_SYSROOT")?))
            .with_dependencies(
                &metadata,
                "example",
                &Path::new(metadata["target_directory"].as_str().unwrap()).join("doc"),
            )?;
        api.index_module("std::f32::consts")?;
        api.index_module("std::process")?;
        api.index_module("search")?;
        assert_eq!(
            api.constant_subset("std::f32::consts", &["PI"])?
                .lookup(&Symbol::new("std::f32::consts", "PI")),
            Lookup::Found(primitive("f32"))
        );
        assert!(api.names("std::f32::consts").is_none());
        for (ns, name, ty) in [("search", "memchr", "u8"), ("std::process", "exit", "i32")] {
            let Lookup::Found(Type::Function { params, .. }) = api.lookup(&Symbol::new(ns, name))
            else {
                panic!("missing {ns}::{name}")
            };
            assert_eq!(params[0], primitive(ty));
        }
        use super::super::{RustGrammar, RustSemantics};
        let api = std::sync::Arc::new(api);
        for mode in [RustSemantics::Cpu, RustSemantics::Cuda] {
            let grammar = RustGrammar {
                references: vec![],
                mode,
                provider: Some(api.clone()),
                bytes: HashMap::new(),
                stops: Default::default(),
            };
            let mut cursor = grammar.cursor(&burn::tensor::Device::cuda(0))?;
            for bad in [
                "fn f(){std::process::exit(true);}",
                "fn f(){let n=search::memchr(false, buf);}",
                "fn f(){let x:u32=std::f32::consts::PI;}",
            ] {
                assert!(!cursor.advance(bad.as_bytes(), bad.as_bytes())?, "{bad}");
            }
            let good=b"fn f(){let x:f32=std::f32::consts::PI; let n=search::memchr(1u8,buf); std::process::exit(0i32);}";
            assert!(cursor.advance(good, good)?);
        }
        Ok(())
    }
}
