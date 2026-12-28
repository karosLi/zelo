# Zelo VS Code Extension (`kiln-sh/Zelo`)

Provides syntax highlighting (`.zl`, `f"..."` interpolation, `enum`/`match`, `table`, `shared`, `gpu for`) and live Language Server Protocol integration via `zelo lsp` (Octagon/DBM diagnostics, hover proof witnesses, `/* DBM proved */` inlay hints, completions, and document symbols).

## Local Installation

```sh
# 1. Build the Zelo compiler (includes `zelo lsp`)
cargo build --release

# 2. Install VS Code LSP client dependency and open in Extension Development Host
cd editors/vscode
npm install
code --extensionDevelopmentPath="$PWD" ../..
```

Or configure `"zelo.serverPath": "/path/to/Zelo/target/release/zelo"` in your VS Code settings.
