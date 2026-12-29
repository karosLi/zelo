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
    pub capabilities: Option<Vec<String>>,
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
            if cwd.join("src/main.zl").is_file() {
                match write_lockfile(&cwd) {
                    Ok(_) => {
                        println!("initialized zelo.toml and zelo.lock for `{}`", name);
                        0
                    }
                    Err(e) => {
                        eprintln!("zelo pkg init: wrote zelo.toml, but lockfile failed: {}", e);
                        1
                    }
                }
            } else {
                println!(
                    "initialized zelo.toml for `{}` (create src/main.zl and run `zelo pkg lock`)",
                    name
                );
                0
            }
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
            let content = match fs::read_to_string(&manifest_path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("zelo pkg add: cannot read zelo.toml: {}", e);
                    return 1;
                }
            };
            let orig_content = content.clone();
            let caps_str: Vec<String> = caps.iter().map(|c| format!("\"{}\"", c)).collect();
            let entry_line = format!(
                "{} = {{ path = \"{}\", allow = [{}] }}",
                dep_name,
                dp,
                caps_str.join(", ")
            );
            // Replace existing entry in `[dependencies]`, or insert right before the next `[section]` header!
            let mut replaced = false;
            let mut saw_deps_section = false;
            let mut in_deps = false;
            let mut inserted_before_next_section = false;
            let mut out_lines: Vec<String> = Vec::new();
            for raw in content.lines() {
                let stripped = raw.split('#').next().unwrap_or("").trim();
                if stripped.starts_with('[') && stripped.ends_with(']') {
                    if in_deps && !replaced && !inserted_before_next_section {
                        out_lines.push(entry_line.clone());
                        inserted_before_next_section = true;
                    }
                    let sec = stripped[1..stripped.len() - 1]
                        .trim()
                        .trim_matches('"')
                        .trim_matches('\'');
                    in_deps = sec == "dependencies";
                    if in_deps {
                        saw_deps_section = true;
                    }
                    out_lines.push(raw.to_string());
                    continue;
                }
                if in_deps {
                    if let Some((k, _)) = stripped.split_once('=') {
                        let k_dec = k.trim().trim_matches('"').trim_matches('\'');
                        if k_dec == dep_name {
                            out_lines.push(entry_line.clone());
                            replaced = true;
                            continue;
                        }
                    }
                }
                out_lines.push(raw.to_string());
            }
            if !replaced && !inserted_before_next_section {
                if !saw_deps_section {
                    if !out_lines.is_empty() && !out_lines.last().is_some_and(|l| l.is_empty()) {
                        out_lines.push(String::new());
                    }
                    out_lines.push("[dependencies]".to_string());
                }
                out_lines.push(entry_line);
            }
            let mut new_content = out_lines.join("\n");
            new_content.push('\n');
            if let Err(e) = zelo_syntax::parse_zelo_manifest_str(
                &new_content,
                &manifest_path.display().to_string(),
            ) {
                eprintln!("zelo pkg add: resulting manifest is invalid: {}", e);
                return 1;
            }
            if let Err(e) = fs::write(&manifest_path, new_content) {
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
                    let _ = fs::write(&manifest_path, orig_content);
                    eprintln!("zelo pkg lock error (reverted zelo.toml): {}", e);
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
                match &m.capabilities {
                    Some(caps) => println!("Allowed capabilities: [{}]", caps.join(", ")),
                    None => println!("Allowed capabilities: (unrestricted)"),
                }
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
    let parsed = zelo_syntax::parse_zelo_manifest_str(&text, &path.display().to_string())?;
    let mut deps = BTreeMap::new();
    for d in parsed.deps {
        deps.insert(
            d.name,
            DepSpec {
                path: d.path,
                allow_caps: d.allow_caps,
            },
        );
    }
    Ok(PackageManifest {
        name: parsed.name,
        version: parsed.version,
        edition: parsed.edition,
        entry: parsed.entry,
        capabilities: parsed.capabilities,
        deps,
    })
}

pub fn write_lockfile(project_root: &Path) -> Result<usize, String> {
    let manifest = parse_manifest(&project_root.join("zelo.toml"))?;
    let (entry_hash, dep_loaded) = hash_root_and_collect_loaded(project_root, &manifest)?;
    let mut lock = String::from("# Zelo deterministic lockfile v1 (SHA-256 content-addressed)\n\n");

    match &manifest.capabilities {
        Some(caps) => {
            lock.push_str(&format!(
                "[[package]]\nname = \"{}\"\nversion = \"{}\"\nsha256 = \"{}\"\ncapabilities = [{}]\n\n",
                manifest.name,
                manifest.version,
                entry_hash,
                caps.iter()
                    .map(|c| format!("\"{}\"", c))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        None => {
            lock.push_str(&format!(
                "[[package]]\nname = \"{}\"\nversion = \"{}\"\nsha256 = \"{}\"\ncapabilities_unrestricted = true\n\n",
                manifest.name, manifest.version, entry_hash
            ));
        }
    }

    let mut count = 1usize;
    for (dep_name, spec) in &manifest.deps {
        let dep_root = project_root.join(&spec.path);
        let extra = dep_loaded.get(dep_name).map(|v| v.as_slice()).unwrap_or(&[]);
        let h = hash_dep_package(&dep_root, extra)?;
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

#[derive(Debug, Clone)]
struct LockedPkg {
    sha256: String,
    caps: Option<Vec<String>>,
    unrestricted: bool,
}

pub fn verify_lockfile(project_root: &Path) -> Result<usize, String> {
    let manifest = parse_manifest(&project_root.join("zelo.toml"))?;
    let lock_text = fs::read_to_string(project_root.join("zelo.lock"))
        .map_err(|e| format!("cannot read zelo.lock: {}", e))?;

    let mut locked: BTreeMap<String, LockedPkg> = BTreeMap::new();
    let mut cur_name = String::new();
    let mut cur_sha = String::new();
    let mut cur_caps: Option<Vec<String>> = None;
    let mut cur_unrestricted = false;
    let flush = |locked: &mut BTreeMap<String, LockedPkg>,
                 name: &mut String,
                 sha: &mut String,
                 caps: &mut Option<Vec<String>>,
                 unrestricted: &mut bool|
     -> Result<(), String> {
        if !name.is_empty() {
            let key = std::mem::take(name);
            if locked.contains_key(&key) {
                return Err(format!("duplicate `[[package]]` record `{}` in zelo.lock", key));
            }
            if *unrestricted && caps.is_some() {
                return Err(format!(
                    "conflicting capability policy in zelo.lock record `{}`",
                    key
                ));
            }
            locked.insert(
                key,
                LockedPkg {
                    sha256: std::mem::take(sha),
                    caps: caps.take(),
                    unrestricted: std::mem::take(unrestricted),
                },
            );
        }
        Ok(())
    };
    for raw in lock_text.lines() {
        let line = raw.trim();
        if line == "[[package]]" {
            flush(
                &mut locked,
                &mut cur_name,
                &mut cur_sha,
                &mut cur_caps,
                &mut cur_unrestricted,
            )?;
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue };
        match k.trim() {
            "name" => cur_name = unquote(v),
            "sha256" => cur_sha = unquote(v),
            "capabilities" | "allow_capabilities" => cur_caps = Some(parse_str_list(v)),
            "capabilities_unrestricted" => cur_unrestricted = v.trim() == "true",
            _ => {}
        }
    }
    flush(
        &mut locked,
        &mut cur_name,
        &mut cur_sha,
        &mut cur_caps,
        &mut cur_unrestricted,
    )?;

    let (entry_hash, dep_loaded) = hash_root_and_collect_loaded(project_root, &manifest)?;
    let Some(root_rec) = locked.get(&manifest.name) else {
        return Err(format!("root package `{}` missing from zelo.lock", manifest.name));
    };
    if root_rec.sha256 != entry_hash {
        return Err(format!(
            "SHA-256 mismatch for root package `{}` (lock {}, disk {})",
            manifest.name, root_rec.sha256, entry_hash
        ));
    }
    let exp_root_policy: Option<Vec<String>> = if root_rec.unrestricted {
        None
    } else if let Some(ref c) = root_rec.caps {
        Some(c.clone())
    } else {
        return Err(format!(
            "missing capability policy for root package `{}` in zelo.lock",
            manifest.name
        ));
    };
    if exp_root_policy != manifest.capabilities {
        return Err(format!(
            "capability allowlist drift for root package `{}` (lock {:?}, zelo.toml {:?})",
            manifest.name, exp_root_policy, manifest.capabilities
        ));
    }

    let mut verified = 1usize;
    for (dep_name, spec) in &manifest.deps {
        let dep_root = project_root.join(&spec.path);
        let extra = dep_loaded.get(dep_name).map(|v| v.as_slice()).unwrap_or(&[]);
        let actual_sha = hash_dep_package(&dep_root, extra)?;
        let Some(dep_rec) = locked.get(dep_name) else {
            return Err(format!("dependency `{}` missing from zelo.lock (run `zelo pkg lock`)", dep_name));
        };
        if dep_rec.sha256 != actual_sha {
            return Err(format!(
                "SHA-256 tampering detected in dependency `{}` (lock {}, disk {})",
                dep_name, dep_rec.sha256, actual_sha
            ));
        }
        if dep_rec.unrestricted {
            return Err(format!(
                "dependency `{}` cannot be marked capabilities_unrestricted in zelo.lock",
                dep_name
            ));
        }
        let Some(ref exp_caps) = dep_rec.caps else {
            return Err(format!(
                "missing allow_capabilities for dependency `{}` in zelo.lock",
                dep_name
            ));
        };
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

/// Hashes all root package sources + selected entry path + loaded import edges (propagating loader errors!),
/// and returns any loaded files belonging to each declared dependency so they are included in that dep's digest.
fn hash_root_and_collect_loaded(
    project_root: &Path,
    manifest: &PackageManifest,
) -> Result<(String, BTreeMap<String, Vec<PathBuf>>), String> {
    let entry_path = project_root.join(&manifest.entry);
    if !entry_path.exists() {
        return Err(format!("entry file `{}` does not exist", entry_path.display()));
    }
    let expected_manifest = fs::canonicalize(project_root.join("zelo.toml"))
        .map_err(|e| format!("failed to canonicalize project `zelo.toml`: {}", e))?;
    let entry_canon = fs::canonicalize(&entry_path)
        .map_err(|e| format!("failed to canonicalize `{}`: {}", entry_path.display(), e))?;
    let dep_roots: Vec<(String, PathBuf)> = manifest
        .deps
        .iter()
        .map(|(name, s)| {
            let p = project_root.join(&s.path);
            let canon = fs::canonicalize(&p).unwrap_or(p);
            (name.clone(), canon)
        })
        .collect();
    let dep_dirs: Vec<PathBuf> = dep_roots.iter().map(|(_, p)| p.clone()).collect();

    let (_, loaded) = zelo_syntax::load_program_with_files(&entry_path).map_err(|diags| {
        diags
            .into_iter()
            .map(|d| d.message)
            .collect::<Vec<_>>()
            .join("; ")
    })?;

    let mut files: Vec<PathBuf> = Vec::new();
    let mut dep_loaded: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    let entry_dir = entry_path.parent().unwrap_or(project_root);
    collect_source_files(entry_dir, &dep_dirs, &mut files)?;

    let mut saw_expected_manifest = false;
    let mut loaded_root_order: Vec<PathBuf> = Vec::new();
    for f in loaded {
        if f.file_name().is_some_and(|n| n == "zelo.toml") {
            let canon_m = fs::canonicalize(&f)
                .map_err(|e| format!("failed to canonicalize `{}`: {}", f.display(), e))?;
            if canon_m != expected_manifest {
                return Err(format!(
                    "entry `{}` resolved shadowed manifest `{}` instead of `{}`",
                    manifest.entry,
                    canon_m.display(),
                    expected_manifest.display()
                ));
            }
            saw_expected_manifest = true;
            continue;
        }
        let canon = fs::canonicalize(&f)
            .map_err(|e| format!("failed to canonicalize `{}`: {}", f.display(), e))?;
        if let Some((dep_name, _)) = dep_roots
            .iter()
            .find(|(_, d)| canon == *d || canon.starts_with(d))
        {
            dep_loaded.entry(dep_name.clone()).or_default().push(canon);
        } else {
            loaded_root_order.push(canon.clone());
            files.push(canon);
        }
    }
    if !saw_expected_manifest {
        return Err(format!(
            "entry `{}` did not resolve under project manifest `{}`",
            manifest.entry,
            expected_manifest.display()
        ));
    }
    files.sort();
    files.dedup();
    if files.is_empty() {
        return Err(format!("no source files found for root package `{}`", manifest.name));
    }
    let root_canon = fs::canonicalize(project_root).unwrap_or_else(|_| project_root.to_path_buf());
    let mut acc = Vec::new();
    // Bind selected entry logical + canonical path into the root digest!
    acc.extend_from_slice(b"entry:");
    acc.extend_from_slice(manifest.entry.as_bytes());
    acc.push(0);
    let entry_rel = entry_canon.strip_prefix(&root_canon).unwrap_or(&entry_canon);
    acc.extend_from_slice(entry_rel.to_string_lossy().as_bytes());
    acc.push(0xff);
    // Bind resolved root import sequence (catches symlink retargeting between existing files!)
    for lp in &loaded_root_order {
        acc.extend_from_slice(b"load:");
        let rel = lp.strip_prefix(&root_canon).unwrap_or(lp);
        acc.extend_from_slice(rel.to_string_lossy().as_bytes());
        acc.push(0);
    }
    acc.push(0xff);
    for p in files {
        let rel = p.strip_prefix(&root_canon).unwrap_or(&p);
        acc.extend_from_slice(rel.to_string_lossy().as_bytes());
        acc.push(0);
        let bytes = fs::read(&p).map_err(|e| format!("failed to read `{}`: {}", p.display(), e))?;
        acc.extend_from_slice(&bytes);
        acc.push(0xff);
    }
    let digest = sha256(&acc);
    Ok((digest.iter().map(|b| format!("{:02x}", b)).collect(), dep_loaded))
}

fn hash_dep_package(path: &Path, extra_loaded: &[PathBuf]) -> Result<String, String> {
    if !path.exists() {
        return Err(format!("path `{}` does not exist", path.display()));
    }
    let root_canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut entries: Vec<(PathBuf, PathBuf)> = Vec::new();
    collect_dep_files(path, &mut entries)?;
    let mut files: Vec<PathBuf> = Vec::new();
    for (_, canon) in &entries {
        files.push(canon.clone());
    }
    for f in extra_loaded {
        files.push(f.clone());
    }
    files.sort();
    files.dedup();
    let mut acc = Vec::new();
    // Bind logical -> canonical mapping for every file/symlink inside the dep directory
    for (logical, canon) in &entries {
        acc.extend_from_slice(b"map:");
        let lrel = logical.strip_prefix(path).unwrap_or(logical);
        let crel = canon.strip_prefix(&root_canon).unwrap_or(canon);
        acc.extend_from_slice(lrel.to_string_lossy().as_bytes());
        acc.push(0);
        acc.extend_from_slice(crel.to_string_lossy().as_bytes());
        acc.push(0);
    }
    acc.push(0xff);
    // Bind ordered canonical paths actually loaded for this dependency
    for lp in extra_loaded {
        acc.extend_from_slice(b"load:");
        let rel = lp.strip_prefix(&root_canon).unwrap_or(lp);
        acc.extend_from_slice(rel.to_string_lossy().as_bytes());
        acc.push(0);
    }
    acc.push(0xff);
    for p in files {
        let rel = p.strip_prefix(&root_canon).unwrap_or(&p);
        acc.extend_from_slice(rel.to_string_lossy().as_bytes());
        acc.push(0);
        let b = fs::read(&p).map_err(|e| format!("failed to read `{}`: {}", p.display(), e))?;
        acc.extend_from_slice(&b);
        acc.push(0xff);
    }
    let digest = sha256(&acc);
    Ok(digest.iter().map(|b| format!("{:02x}", b)).collect())
}

fn collect_source_files(dir: &Path, exclude_dirs: &[PathBuf], out: &mut Vec<PathBuf>) -> Result<(), String> {
    let rd = fs::read_dir(dir).map_err(|e| format!("failed to read directory `{}`: {}", dir.display(), e))?;
    let mut entries: Vec<PathBuf> = Vec::new();
    for entry in rd {
        entries.push(entry.map_err(|e| e.to_string())?.path());
    }
    entries.sort();
    for p in entries {
        let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if exclude_dirs.iter().any(|d| canon == *d || canon.starts_with(d)) {
            continue;
        }
        if p.is_dir() {
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if fname != ".git" && fname != "target" {
                collect_source_files(&p, exclude_dirs, out)?;
            }
        } else if p.extension().is_some_and(|e| e == "zl") {
            out.push(canon);
        }
    }
    Ok(())
}

fn collect_dep_files(path: &Path, out: &mut Vec<(PathBuf, PathBuf)>) -> Result<(), String> {
    if path.is_file() {
        let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        out.push((path.to_path_buf(), canon));
    } else if path.is_dir() {
        let rd = fs::read_dir(path).map_err(|e| format!("failed to read directory `{}`: {}", path.display(), e))?;
        let mut entries: Vec<PathBuf> = Vec::new();
        for entry in rd {
            entries.push(entry.map_err(|e| e.to_string())?.path());
        }
        entries.sort();
        for p in entries {
            if p.is_dir() {
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname != ".git" && fname != "target" {
                    collect_dep_files(&p, out)?;
                }
            } else if p.extension().is_some_and(|e| e == "zl")
                || p.file_name().is_some_and(|n| n == "zelo.toml")
            {
                let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                out.push((p, canon));
            }
        }
    }
    Ok(())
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
