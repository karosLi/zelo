# Zelo VS Code & Editor LSP Integration (`karosLi/zelo`)

`zeloc` includes a **100% pure-Zelo Language Server** (`zeloc lsp`) speaking LSP 3.17 over stdio:

- Live diagnostics on `didOpen`, `didChange`, and `didSave` (including unsaved buffer overrides)
- Hover cards with full typed signatures, capabilities (`with ffi/io/fs/net`), and **Octagon DBM static proof witnesses** (`bounds`, `div!=0`, `non-negative`)
- Go-to-Definition (`fn`, `struct`, `enum`, `const`, including cross-module imports)
- Document symbols, completion, and `/* DBM proved: ... */` inlay hints

## VS Code / Cursor (Zero `.js` in Repository)

Generate a ready-to-load VS Code extension directory on demand:

```sh
./build/zeloc lsp --emit-vscode /tmp/zelo-vscode-lsp
cd /tmp/zelo-vscode-lsp && npm install vscode-languageclient
code --extensionDevelopmentPath=/tmp/zelo-vscode-lsp .
```

## Neovim / Helix / Zed

Point any LSP client at `zeloc lsp` with filetype `zelo` (`.zl`).
