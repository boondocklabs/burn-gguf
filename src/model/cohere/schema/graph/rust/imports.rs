//! Resolve completed explicit use trees in source order. The checker
//! commits a snapshot only on success. Draft plans use private snapshots.
use super::semantics::ident;
use std::collections::HashMap;

#[derive(Default, Clone)]
pub(super) struct Imports {
    scopes: Vec<HashMap<String, String>>,
}

pub(super) fn is_use(words: &[&str]) -> bool {
    matches!(words, ["use", ..] | ["pub", "use", ..])
}

impl Imports {
    pub(super) fn enter(&mut self) {
        if self.scopes.is_empty() {
            self.scopes.push(Default::default());
        }
        self.scopes.push(Default::default());
    }
    pub(super) fn leave(&mut self) {
        self.scopes.pop();
    }

    pub(super) fn resolve(&self, path: &str) -> String {
        let (root, tail) = path.split_once("::").unwrap_or((path, ""));
        let Some(base) = self.scopes.iter().rev().find_map(|s| s.get(root)) else {
            return path.to_owned();
        };
        if tail.is_empty() {
            base.clone()
        } else {
            format!("{base}::{tail}")
        }
    }

    pub(super) fn record(&mut self, words: &[&str]) -> Vec<(String, String)> {
        let words = words.strip_prefix(&["pub"]).unwrap_or(words);
        let Some(words) = words.strip_prefix(&["use"]) else {
            return vec![];
        };
        let mut items = vec![];
        if !parse(words, "", 0, &mut items) {
            return vec![];
        }
        for (_, path) in &mut items {
            *path = self.resolve(path);
        }
        if self.scopes.is_empty() {
            self.scopes.push(Default::default());
        }
        self.scopes
            .last_mut()
            .unwrap()
            .extend(items.iter().cloned());
        items
    }
}

fn parse(
    mut words: &[&str],
    prefix: &str,
    depth: usize,
    items: &mut Vec<(String, String)>,
) -> bool {
    if depth > 32 {
        return false;
    }
    let mut base = prefix.to_owned();
    while let [part, ":", ":", tail @ ..] = words {
        if !ident(part) {
            return false;
        }
        base.push_str(part);
        base.push_str("::");
        words = tail;
    }
    if let ["{", inner @ .., "}"] = words {
        let mut nesting = 0usize;
        let mut start = 0;
        for (i, t) in inner.iter().enumerate() {
            match *t {
                "{" => nesting += 1,
                "}" if nesting > 0 => nesting -= 1,
                "," if nesting == 0 => {
                    if !parse(&inner[start..i], &base, depth + 1, items) {
                        return false;
                    }
                    start = i + 1;
                }
                _ => (),
            }
        }
        return nesting == 0
            && (start == inner.len() || parse(&inner[start..], &base, depth + 1, items));
    }
    let (name, rename) = match words {
        [name] => (*name, None),
        [name, "as", alias] if ident(alias) => (*name, Some(*alias)),
        _ => return false,
    };
    if !ident(name) {
        return false;
    }
    let path = if name == "self" {
        base.trim_end_matches("::").to_owned()
    } else {
        format!("{base}{name}")
    };
    let alias = rename.unwrap_or_else(|| path.rsplit("::").next().unwrap());
    if alias != "_" && !alias.is_empty() {
        items.push((alias.to_owned(), path));
    }
    true
}
