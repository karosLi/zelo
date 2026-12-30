# Zelo VS Code Extension (`karosLi/zelo`)

Provides syntax highlighting (`.zl`, `f"..."` interpolation, `trait`/`impl`, `Slice`, `Option`/`Result`/`?`, `enum`/`match`, `Map`, `table`, `shared`, `gpu for`, `@test`/`@bench`) and live multi-file Language Server Protocol integration via `zelo lsp` (multi-file import diagnostics, cross-file Go-to-Definition, context-aware `.` & `::` completion, hover proof witnesses, `/* DBM proved */` inlay hints, and document symbols).

## Install from `.vsix` (Recommended)

Download `zelo-vscode-v1.0.0.vsix` from GitHub Releases — or build it locally with zero Node/npm dependencies:

```sh
python3 scripts/package_vsix.py --out zelo-vscode-v1.0.0.vsix
code --install-extension zelo-vscode-v1.0.0.vsix
```

Or in VS Code / Cursor: open the Extensions sidebar (`Cmd+Shift+X`), click `...` -> **Install from VSIX...**, and choose `zelo-vscode-v1.0.0.vsix`.

## Local Extension Development Host

```sh
# 1. Build the Zelo compiler (includes `zelo lsp`)
cargo build --release

# 2. Install VS Code LSP client dependency and open in Extension Development Host
cd editors/vscode
npm install
code --extensionDevelopmentPath="$PWD" ../..
```

Configure `"zelo.serverPath": "/path/to/zelo"` in VS Code settings if `zelo` is not on your `PATH`.
