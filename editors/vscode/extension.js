const path = require("path");
const fs = require("fs");
const vscode = require("vscode");

let client;

function resolveServerPath() {
  const cfg = vscode.workspace.getConfiguration("zelo");
  const configured = cfg.get("serverPath", "zelo");
  if (configured && configured !== "zelo") {
    return configured;
  }
  const folders = vscode.workspace.workspaceFolders || [];
  for (const folder of folders) {
    const localRelease = path.join(folder.uri.fsPath, "target", "release", "zelo");
    if (fs.existsSync(localRelease)) {
      return localRelease;
    }
  }
  return "zelo";
}

function activate(context) {
  let langClient;
  try {
    langClient = require("vscode-languageclient/node");
  } catch (_err) {
    // Lightweight syntax-only VSIX (packaged without node_modules): syntax highlighting
    // and language configuration remain active without showing an error popup.
    const out = vscode.window.createOutputChannel("Zelo");
    out.appendLine(
      "Zelo syntax highlighting active. Install vscode-languageclient or use the release VSIX to enable live `zelo lsp` proof hints."
    );
    context.subscriptions.push(out);
    return;
  }

  const { LanguageClient, TransportKind } = langClient;
  const serverCommand = resolveServerPath();
  const serverOptions = {
    command: serverCommand,
    args: ["lsp"],
    transport: TransportKind.stdio,
  };
  const clientOptions = {
    documentSelector: [{ scheme: "file", language: "zelo" }],
  };

  client = new LanguageClient("zeloLsp", "Zelo Language Server", serverOptions, clientOptions);
  context.subscriptions.push(client.start());
}

function deactivate() {
  if (!client) {
    return undefined;
  }
  return client.stop();
}

module.exports = { activate, deactivate };
