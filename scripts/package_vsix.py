#!/usr/bin/env python3
"""Zero-dependency pure-Python VS Code .vsix packager for editors/vscode/.

Produces a standard OPC / VS Code Extension archive (.vsix) containing:
  - [Content_Types].xml
  - extension.vsixmanifest
  - extension/... (all files under editors/vscode/)

No Node.js, npm, or vsce installation is required.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape


FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)

CONTENT_TYPES_XML = """<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension=".vsixmanifest" ContentType="text/xml"/>
  <Default Extension=".json" ContentType="application/json"/>
  <Default Extension=".js" ContentType="application/javascript"/>
  <Default Extension=".cjs" ContentType="application/javascript"/>
  <Default Extension=".mjs" ContentType="application/javascript"/>
  <Default Extension=".ts" ContentType="text/plain"/>
  <Default Extension=".md" ContentType="text/markdown"/>
  <Default Extension=".txt" ContentType="text/plain"/>
  <Default Extension=".svg" ContentType="image/svg+xml"/>
  <Default Extension=".png" ContentType="image/png"/>
  <Default Extension=".map" ContentType="application/json"/>
</Types>
"""


def build_vsix_manifest(pkg: dict, has_readme: bool) -> str:
    publisher = escape(str(pkg.get("publisher", "kiln-sh")))
    name = escape(str(pkg["name"]))
    version = escape(str(pkg["version"]))
    display_name = escape(str(pkg.get("displayName", pkg["name"])))
    description = escape(str(pkg.get("description", "")))
    categories = escape(",".join(pkg.get("categories", ["Programming Languages"])))
    engine = escape(str(pkg.get("engines", {}).get("vscode", "^1.85.0")))
    repo_raw = pkg.get("repository", "")
    repo_url = escape(
        str(repo_raw.get("url", "") if isinstance(repo_raw, dict) else repo_raw)
    )

    extra_assets = ""
    if has_readme:
        extra_assets = (
            '\n    <Asset Type="Microsoft.VisualStudio.Services.Content.Details" '
            'Path="extension/README.md" Addressable="true" />'
        )

    repo_prop = ""
    if repo_url:
        repo_prop = (
            f'\n      <Property Id="Microsoft.VisualStudio.Services.Links.Source" '
            f'Value="{repo_url}" />'
        )

    return f"""<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011" xmlns:d="http://schemas.microsoft.com/developer/vsx-schema-design/2011">
  <Metadata>
    <Identity Language="en-US" Id="{name}" Version="{version}" Publisher="{publisher}" />
    <DisplayName>{display_name}</DisplayName>
    <Description xml:space="preserve">{description}</Description>
    <Categories>{categories}</Categories>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="{engine}" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionDependencies" Value="" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionPack" Value="" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionKind" Value="workspace" />{repo_prop}
    </Properties>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code" />
  </Installation>
  <Dependencies />
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true" />{extra_assets}
  </Assets>
</PackageManifest>
"""


def write_zip_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
    info = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    zf.writestr(info, data)


def collect_extension_files(src_dir: Path, include_node_modules: bool) -> list[Path]:
    files: list[Path] = []
    for root, dirs, filenames in os.walk(src_dir):
        root_path = Path(root)
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in {".git", "__pycache__"}
            and (include_node_modules or d != "node_modules")
        )
        for fname in sorted(filenames):
            if fname in {".DS_Store", "package-lock.json"} or fname.endswith(".vsix"):
                continue
            files.append(root_path / fname)
    return files


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_src = repo_root / "editors" / "vscode"

    parser = argparse.ArgumentParser(
        description="Package editors/vscode into a VS Code .vsix extension archive."
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=default_src,
        help="Path to the VS Code extension source directory (default: editors/vscode)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .vsix file path (default: dist/zelo-vscode-v<version>.vsix)",
    )
    parser.add_argument(
        "--exclude-node-modules",
        action="store_true",
        help="Exclude node_modules even if present (syntax-only lightweight VSIX)",
    )
    args = parser.parse_args()

    src_dir = args.src.resolve()
    pkg_path = src_dir / "package.json"
    if not pkg_path.is_file():
        print(f"error: package.json not found under {src_dir}", file=sys.stderr)
        return 1

    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    version = pkg["version"]
    out_path = (
        args.out.resolve()
        if args.out is not None
        else (repo_root / "dist" / f"zelo-vscode-v{version}.vsix")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    include_nm = not args.exclude_node_modules
    files = collect_extension_files(src_dir, include_node_modules=include_nm)
    has_readme = (src_dir / "README.md").is_file()
    manifest_xml = build_vsix_manifest(pkg, has_readme=has_readme)

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        write_zip_bytes(zf, "[Content_Types].xml", CONTENT_TYPES_XML.encode("utf-8"))
        write_zip_bytes(zf, "extension.vsixmanifest", manifest_xml.encode("utf-8"))
        for fpath in files:
            rel = fpath.relative_to(src_dir).as_posix()
            write_zip_bytes(zf, f"extension/{rel}", fpath.read_bytes())

    size_bytes = out_path.stat().st_size
    print(
        f"packaged {out_path} ({len(files) + 2} entries, {size_bytes} B, version {version})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
