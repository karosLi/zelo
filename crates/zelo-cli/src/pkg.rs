use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use zelo_codegen_native::sha256::sha256;
use zelo_syntax::STD_MODULES;

#[derive(Debug, Clone)]
pub struct PackageManifest {
    pub name: String,
    pub version: String,
    pub edition: String,
    pub entry: String,
    pub capabilities: Vec<String>,
    pub deps: BTreeMap<String, DepSpec>,
}

#[derive(Debug, Clone)]
pub struct DepSpec {
    pub path: String,
    pub allow_caps: Vec<String>,
}

/// Scaffolds a complete Zelo project (`zelo.toml`, `zelo.lock`, `src/main.zl`, `tests/basic.zl`).
pub fn cmd_new(args: &[String]) -> i32 {
    let Some(name) = args.first() else {
        eprintln!("zelo new <project_name>");
        return 2;
    };
    let root = PathBuf::from(name);
    if root.exists() {
        eprintln!("zelo new: directory `{}` already exists", root.display());
        return 1;
    }
    let src_dir = root.join("src");
    let test_dir = root.join("tests");
    if let Err(e) = fs::create_dir_all(&src_dir).and_then(|_| fs::create_dir_all(&test_dir)) {
        eprintln!("zelo new: {}", e);
        return 1;
    }

    let manifest = format!(
        "[package]\nname = \"{}\"\nversion = \"0.1.0\"\nedition = \"2026\"\nentry = \"src/main.zl\"\n\n[capabilities]\nallow = [\"io\"]\n\n[dependencies]\n",
        name
    );
    let main_zl = r#"use std.math
use std.bits

table Vec2 {
    x: f32,
    y: f32,
}

fn main() -> i64 with io {
    let g = math.gcd(84, 36)
    let p = bits.popcnt(255)
    println_i64(g + p)
    0
}
"#;
    let test_zl = r#"use std.math

@test
fn test_math_basics() {
    assert math.gcd(48, 18) == 6
    assert math.isqrt(144) == 12
}
"#;

    let _ = fs::write(root.join("zelo.toml"), &manifest);
    let _ = fs::write(src_dir.join("main.zl"), main_zl);
    let _ = fs::write(test_dir.join("basic.zl"), test_zl);
    if let Err(e) = write_lockfile(&root) {
        eprintln!("zelo new: lockfile warning: {}", e);
    }
    println!(
        "created Zelo project `{}` (zelo.toml + zelo.lock + src/main.zl + tests/basic.zl)",
        root.display()
    );
    0
}

pub fn cmd_pkg(args: &[String]) -> i32 {
    let Some(sub) = args.first().map(|s| s.as_str()) else {
        println!(
            "Usage:\n  \
             zelo pkg init [name]\n  \
             zelo pkg add <dep_name> --path <dir> [--allow <cap>]\n  \
             zelo pkg lock\n  \
             zelo pkg verify\n  \
             zelo pkg list\n  \
             zelo pkg std"
        );
        return 0;
    };
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    match sub {
        "init" => {
            let name = args
                .get(1)
                .cloned()
                .unwrap_or_else(|| {
                    cwd.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("zelo_app")
                        .to_string()
                });
            let manifest_path = cwd.join("zelo.toml");
            if manifest_path.exists() {
                eprintln!("zelo pkg init: zelo.toml already exists");
                return 1;
            }
            let manifest = format!(
                "[package]\nname = \"{}\"\nversion = \"0.1.0\"\nedition = \"2026\"\nentry = \"src/main.zl\"\n\n[capabilities]\nallow = [\"io\"]\n\n[dependencies]\n",
                name
            );
            if let Err(e) = fs::write(&manifest_path, manifest) {
                eprintln!("zelo pkg init: {}", e);
                return 1;
            }
            let _ = write_lockfile(&cwd);
            println!("initialized zelo.toml and zelo.lock for `{}`", name);
            0
        }
        "add" => {
            let Some(dep_name) = args.get(1) else {
                eprintln!("zelo pkg add <name> --path <dir> [--allow <cap>]");
                return 2;
            };
            let mut dep_path = None;
            let mut caps = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--path" if i + 1 < args.len() => {
                        dep_path = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--allow" if i + 1 < args.len() => {
                        caps.push(args[i + 1].clone());
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let Some(dp) = dep_path else {
                eprintln!("zelo pkg add: missing `--path <dir>`");
                return 2;
            };
            let manifest_path = cwd.join("zelo.toml");
            let mut content = match fs::read_to_string(&manifest_path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("zelo pkg add: cannot read zelo.toml: {}", e);
                    return 1;
                }
            };
            let caps_str: Vec<String> = caps.iter().map(|c| format!("\"{}\"", c)).collect();
            let entry = format!(
                "{} = {{ path = \"{}\", allow = [{}] }}\n",
                dep_name,
                dp,
                caps_str.join(", ")
            );
            if !content.contains("[dependencies]") {
                content.push_str("\n[dependencies]\n");
            }
            content.push_str(&entry);
            if let Err(e) = fs::write(&manifest_path, content) {
                eprintln!("zelo pkg add: {}", e);
                return 1;
            }
            match write_lockfile(&cwd) {
                Ok(n) => {
                    println!(
                        "added dependency `{}` (path=`{}`, caps=[{}]) and locked {} package(s) in zelo.lock",
                        dep_name,
                        dp,
                        caps.join(", "),
                        n
                    );
                    0
                }
                Err(e) => {
                    eprintln!("zelo pkg lock error: {}", e);
                    1
                }
            }
        }
        "lock" => match write_lockfile(&cwd) {
            Ok(n) => {
                println!("locked {} package(s) with deterministic SHA-256 digests -> zelo.lock", n);
                0
            }
            Err(e) => {
                eprintln!("zelo pkg lock: {}", e);
                1
            }
        },
        "verify" => match verify_lockfile(&cwd) {
            Ok(n) => {
                println!("zelo pkg verify: ok ({} package(s) match zelo.lock SHA-256 & capability allowlists)", n);
                0
            }
            Err(e) => {
                eprintln!("zelo pkg verify FAILED: {}", e);
                1
            }
        },
        "list" => match parse_manifest(&cwd.join("zelo.toml")) {
            Ok(m) => {
                println!("Package: {} v{} (edition {}, entry: {})", m.name, m.version, m.edition, m.entry);
                println!("Allowed capabilities: [{}]", m.capabilities.join(", "));
                if m.deps.is_empty() {
                    println!("Dependencies: (none)");
                } else {
                    println!("Dependencies:");
                    for (k, d) in &m.deps {
                        println!(
                            "  - {} -> {} (sandbox allow: [{}])",
                            k,
                            d.path,
                            if d.allow_caps.is_empty() {
                                "pure / zero authority".to_string()
                            } else {
                                d.allow_caps.join(", ")
                            }
                        );
                    }
                }
                0
            }
            Err(e) => {
                eprintln!("zelo pkg list: {}", e);
                1
            }
        },
        "std" => {
            println!("Zelo Embedded Standard Library ({} modules):", STD_MODULES.len());
            for m in STD_MODULES {
                println!("  std.{:<12} — {}", m.name, m.summary);
            }
            0
        }
        other => {
            eprintln!("zelo pkg: unknown subcommand `{}`", other);
            2
        }
    }
}

pub fn parse_manifest(path: &Path) -> Result<PackageManifest, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("failed to read `{}`: {}", path.display(), e))?;
    let mut name = String::new();
    let mut version = "0.1.0".to_string();
    let mut edition = "2026".to_string();
    let mut entry = "src/main.zl".to_string();
    let mut capabilities = Vec::new();
    let mut deps = BTreeMap::new();
    let mut section = String::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue };
        let k = k.trim();
        let v = v.trim();
        match section.as_str() {
            "package" => match k {
                "name" => name = unquote(v),
                "version" => version = unquote(v),
                "edition" => edition = unquote(v),
                "entry" => entry = unquote(v),
                _ => {}
            },
            "capabilities" if k == "allow" => {
                capabilities = parse_str_list(v);
            }
            "dependencies" => {
                let path_val = extract_inline_field(v, "path").unwrap_or_else(|| unquote(v));
                let allow_caps = extract_inline_list(v, "allow");
                deps.insert(
                    k.to_string(),
                    DepSpec {
                        path: path_val,
                        allow_caps,
                    },
                );
            }
            _ => {}
        }
    }
    Ok(PackageManifest {
        name,
        version,
        edition,
        entry,
        capabilities,
        deps,
    })
}

pub fn write_lockfile(project_root: &Path) -> Result<usize, String> {
    let manifest = parse_manifest(&project_root.join("zelo.toml"))?;
    let mut lock = String::from("# Zelo deterministic lockfile v1 (SHA-256 content-addressed)\n\n");

    let entry_hash = hash_path_recursive(&project_root.join(&manifest.entry));
    lock.push_str(&format!(
        "[[package]]\nname = \"{}\"\nversion = \"{}\"\nsha256 = \"{}\"\ncapabilities = [{}]\n\n",
        manifest.name,
        manifest.version,
        entry_hash,
        manifest
            .capabilities
            .iter()
            .map(|c| format!("\"{}\"", c))
            .collect::<Vec<_>>()
            .join(", ")
    ));

    let mut count = 1usize;
    for (dep_name, spec) in &manifest.deps {
        let dep_root = project_root.join(&spec.path);
        let h = hash_path_recursive(&dep_root);
        lock.push_str(&format!(
            "[[package]]\nname = \"{}\"\nsource = \"path+{}\"\nsha256 = \"{}\"\nallow_capabilities = [{}]\n\n",
            dep_name,
            spec.path,
            h,
            spec.allow_caps
                .iter()
                .map(|c| format!("\"{}\"", c))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        count += 1;
    }

    fs::write(project_root.join("zelo.lock"), lock).map_err(|e| e.to_string())?;
    Ok(count)
}

pub fn verify_lockfile(project_root: &Path) -> Result<usize, String> {
    let manifest = parse_manifest(&project_root.join("zelo.toml"))?;
    let lock_text = fs::read_to_string(project_root.join("zelo.lock"))
        .map_err(|e| format!("cannot read zelo.lock: {}", e))?;

    let mut locked: BTreeMap<String, (String, Vec<String>)> = BTreeMap::new();
    let mut cur_name = String::new();
    let mut cur_sha = String::new();
    let mut cur_caps: Vec<String> = Vec::new();
    let flush = |locked: &mut BTreeMap<String, (String, Vec<String>)>,
                 name: &mut String,
                 sha: &mut String,
                 caps: &mut Vec<String>| {
        if !name.is_empty() {
            locked.insert(
                std::mem::take(name),
                (std::mem::take(sha), std::mem::take(caps)),
            );
        }
    };
    for raw in lock_text.lines() {
        let line = raw.trim();
        if line == "[[package]]" {
            flush(&mut locked, &mut cur_name, &mut cur_sha, &mut cur_caps);
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue };
        match k.trim() {
            "name" => cur_name = unquote(v),
            "sha256" => cur_sha = unquote(v),
            "capabilities" | "allow_capabilities" => cur_caps = parse_str_list(v),
            _ => {}
        }
    }
    flush(&mut locked, &mut cur_name, &mut cur_sha, &mut cur_caps);

    let entry_hash = hash_path_recursive(&project_root.join(&manifest.entry));
    let Some((exp_root_sha, exp_root_caps)) = locked.get(&manifest.name) else {
        return Err(format!("root package `{}` missing from zelo.lock", manifest.name));
    };
    if exp_root_sha != &entry_hash {
        return Err(format!(
            "SHA-256 mismatch for root package `{}` (lock {}, disk {})",
            manifest.name, exp_root_sha, entry_hash
        ));
    }
    if exp_root_caps != &manifest.capabilities {
        return Err(format!(
            "capability allowlist drift for root package `{}` (lock {:?}, zelo.toml {:?})",
            manifest.name, exp_root_caps, manifest.capabilities
        ));
    }

    let mut verified = 1usize;
    for (dep_name, spec) in &manifest.deps {
        let dep_root = project_root.join(&spec.path);
        let actual_sha = hash_path_recursive(&dep_root);
        let Some((exp_sha, exp_caps)) = locked.get(dep_name) else {
            return Err(format!("dependency `{}` missing from zelo.lock (run `zelo pkg lock`)", dep_name));
        };
        if exp_sha != &actual_sha {
            return Err(format!(
                "SHA-256 tampering detected in dependency `{}` (lock {}, disk {})",
                dep_name, exp_sha, actual_sha
            ));
        }
        if exp_caps != &spec.allow_caps {
            return Err(format!(
                "capability allowlist drift in dependency `{}` (lock {:?}, zelo.toml {:?})",
                dep_name, exp_caps, spec.allow_caps
            ));
        }
        verified += 1;
    }
    Ok(verified)
}

fn hash_path_recursive(path: &Path) -> String {
    let mut acc = Vec::new();
    collect_files_bytes(path, path, &mut acc);
    let digest = sha256(&acc);
    digest.iter().map(|b| format!("{:02x}", b)).collect()
}

fn collect_files_bytes(root: &Path, path: &Path, acc: &mut Vec<u8>) {
    if path.is_file() {
        let rel = path.strip_prefix(root).unwrap_or(path);
        acc.extend_from_slice(rel.to_string_lossy().as_bytes());
        acc.push(0);
        if let Ok(b) = fs::read(path) {
            acc.extend_from_slice(&b);
        }
        acc.push(0xff);
    } else if path.is_dir() {
        if let Ok(rd) = fs::read_dir(path) {
            let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
            entries.sort();
            for p in entries {
                if p.is_dir() {
                    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if fname != ".git" && fname != "target" {
                        collect_files_bytes(root, &p, acc);
                    }
                } else if p.extension().is_some_and(|e| e == "zl")
                    || p.file_name().is_some_and(|n| n == "zelo.toml")
                {
                    collect_files_bytes(root, &p, acc);
                }
            }
        }
    }
}

fn unquote(s: &str) -> String {
    s.trim().trim_matches('"').to_string()
}

fn parse_str_list(s: &str) -> Vec<String> {
    let inner = s.trim().trim_start_matches('[').trim_end_matches(']');
    inner
        .split(',')
        .map(|x| x.trim().trim_matches('"').to_string())
        .filter(|x| !x.is_empty())
        .collect()
}

fn extract_inline_field(s: &str, key: &str) -> Option<String> {
    let needle = format!("{} =", key);
    let pos = s.find(&needle).or_else(|| s.find(&format!("{}=", key)))?;
    let rest = &s[pos + key.len()..];
    let eq = rest.find('=')?;
    let after = rest[eq + 1..].trim_start();
    if let Some(stripped) = after.strip_prefix('"') {
        let end = stripped.find('"')?;
        return Some(stripped[..end].to_string());
    }
    None
}

fn extract_inline_list(s: &str, key: &str) -> Vec<String> {
    let Some(pos) = s.find(key) else { return Vec::new() };
    let rest = &s[pos + key.len()..];
    let Some(lb) = rest.find('[') else { return Vec::new() };
    let Some(rb) = rest[lb..].find(']') else { return Vec::new() };
    parse_str_list(&rest[lb..lb + rb + 1])
}
