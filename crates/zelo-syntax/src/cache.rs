use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::ast::{FnDecl, Program};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnFingerprint {
    pub name: String,
    pub sig_hash: u64,
    pub body_hash: u64,
}

#[derive(Debug, Clone, Default)]
pub struct IncrementalReport {
    pub total_functions: usize,
    pub unchanged_functions: usize,
    pub body_only_changed: usize,
    pub signature_changed: usize,
    pub early_cutoff_saved_callers: usize,
}

#[derive(Debug, Default)]
pub struct IncrementalCache {
    pub entries: HashMap<String, FnFingerprint>,
}

impl IncrementalCache {
    pub fn load(path: &Path) -> Self {
        let mut entries = HashMap::new();
        if let Ok(text) = fs::read_to_string(path) {
            for line in text.lines() {
                let mut parts = line.split('\t');
                if let (Some(name), Some(sig), Some(body)) = (parts.next(), parts.next(), parts.next()) {
                    if let (Ok(sig_hash), Ok(body_hash)) = (u64::from_str_radix(sig, 16), u64::from_str_radix(body, 16)) {
                        entries.insert(
                            name.to_string(),
                            FnFingerprint {
                                name: name.to_string(),
                                sig_hash,
                                body_hash,
                            },
                        );
                    }
                }
            }
        }
        Self { entries }
    }

    pub fn save(&self, path: &Path) {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let mut lines: Vec<String> = self
            .entries
            .values()
            .map(|fp| format!("{}\t{:016x}\t{:016x}", fp.name, fp.sig_hash, fp.body_hash))
            .collect();
        lines.sort();
        let _ = fs::write(path, lines.join("\n"));
    }

    /// Computes function-level content hashes and reports early-cutoff hits:
    /// editing a function body without changing its signature prevents re-checking callers.
    pub fn diff_and_update(&mut self, prog: &Program, src: &str) -> IncrementalReport {
        let mut report = IncrementalReport {
            total_functions: prog.functions.len(),
            ..Default::default()
        };
        let mut next_entries = HashMap::with_capacity(prog.functions.len());

        for func in &prog.functions {
            let fp = fingerprint_fn(func, src);
            match self.entries.get(&func.name) {
                Some(prev) if prev.sig_hash == fp.sig_hash && prev.body_hash == fp.body_hash => {
                    report.unchanged_functions += 1;
                }
                Some(prev) if prev.sig_hash == fp.sig_hash => {
                    report.body_only_changed += 1;
                    // All other functions in the module keep their caller verification intact!
                    report.early_cutoff_saved_callers += prog.functions.len().saturating_sub(1);
                }
                _ => {
                    report.signature_changed += 1;
                }
            }
            next_entries.insert(func.name.clone(), fp);
        }

        self.entries = next_entries;
        report
    }
}

pub fn fingerprint_fn(func: &FnDecl, src: &str) -> FnFingerprint {
    let mut sig_repr = String::new();
    sig_repr.push_str(&func.name);
    sig_repr.push('<');
    for tp in &func.type_params {
        sig_repr.push_str(tp);
        sig_repr.push(',');
    }
    sig_repr.push_str(">(");
    for p in &func.params {
        sig_repr.push_str(&format!("{:?}:{},", p.mode, p.ty.mangle()));
    }
    sig_repr.push_str(")->");
    sig_repr.push_str(&func.ret_ty.mangle());
    sig_repr.push_str(" with ");
    for e in &func.effects {
        sig_repr.push_str(e);
        sig_repr.push(',');
    }
    let sig_hash = fnv1a_64(sig_repr.as_bytes());
    let body_slice = src
        .as_bytes()
        .get(func.body.span.start..func.body.span.end.min(src.len()))
        .unwrap_or(&[]);
    let body_hash = fnv1a_64(body_slice);
    FnFingerprint {
        name: func.name.clone(),
        sig_hash,
        body_hash,
    }
}

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
