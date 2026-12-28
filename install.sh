#!/bin/sh
# Zelo installer (https://github.com/kiln-sh/Zelo)
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/kiln-sh/Zelo/main/install.sh | sh
#   sh install.sh [--version v1.0.0] [--prefix ~/.zelo] [--from-source]

set -eu

REPO="kiln-sh/Zelo"
VERSION="${ZELO_VERSION:-latest}"
PREFIX="${ZELO_INSTALL_DIR:-$HOME/.zelo}"
FROM_SOURCE=0

usage() {
    cat <<'EOF'
Zelo Installer (https://github.com/kiln-sh/Zelo)

Usage:
  install.sh [options]

Options:
  --version <tag>   Release tag to install (e.g. v1.0.0, default: latest)
  --prefix <dir>    Installation directory (default: $HOME/.zelo)
  --from-source     Build locally with Cargo instead of downloading a release tarball
  -h, --help        Show this help message

Environment variables:
  ZELO_VERSION      Same as --version
  ZELO_INSTALL_DIR  Same as --prefix
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --version)
            [ "$#" -ge 2 ] || { echo "install.sh: --version requires an argument" >&2; exit 2; }
            VERSION="$2"
            shift 2
            ;;
        --prefix)
            [ "$#" -ge 2 ] || { echo "install.sh: --prefix requires an argument" >&2; exit 2; }
            PREFIX="$2"
            shift 2
            ;;
        --from-source)
            FROM_SOURCE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "install.sh: unknown option '$1' (try --help)" >&2
            exit 2
            ;;
    esac
done

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"
    case "${os}:${arch}" in
        Darwin:arm64|Darwin:aarch64)
            echo "macos-arm64"
            ;;
        Linux:x86_64|Linux:amd64)
            echo "linux-x64"
            ;;
        *)
            echo "install.sh: unsupported prebuilt target ${os}/${arch}; retry with --from-source" >&2
            exit 1
            ;;
    esac
}

sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    elif command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        echo "install.sh: neither shasum nor sha256sum found" >&2
        exit 1
    fi
}

install_from_source() {
    command -v cargo >/dev/null 2>&1 || {
        echo "install.sh: --from-source requires Rust/Cargo (https://rustup.rs)" >&2
        exit 1
    }

    if [ -f "Cargo.toml" ] && [ -f "runtime/zelo_rt.c" ] && [ -d "crates/zelo-cli" ]; then
        SRC_DIR="$(pwd)"
    else
        TMP_SRC="$(mktemp -d)"
        trap 'rm -rf "$TMP_SRC"' EXIT INT TERM
        echo "==> Cloning https://github.com/${REPO}.git ..."
        git clone --depth 1 "https://github.com/${REPO}.git" "$TMP_SRC/Zelo"
        SRC_DIR="$TMP_SRC/Zelo"
    fi

    echo "==> Building Zelo from source (${SRC_DIR})..."
    (cd "$SRC_DIR" && cargo build --release --bin zelo)

    mkdir -p "${PREFIX}/bin" "${PREFIX}/share/zelo/runtime"
    cp "${SRC_DIR}/target/release/zelo" "${PREFIX}/bin/zelo"
    chmod 0755 "${PREFIX}/bin/zelo"
    cp -R "${SRC_DIR}/runtime/." "${PREFIX}/share/zelo/runtime/"
}

install_prebuilt() {
    command -v curl >/dev/null 2>&1 || { echo "install.sh: curl is required" >&2; exit 1; }
    command -v tar >/dev/null 2>&1 || { echo "install.sh: tar is required" >&2; exit 1; }

    TARGET="$(detect_target)"
    TMPDIR_ZELO="$(mktemp -d)"
    trap 'rm -rf "$TMPDIR_ZELO"' EXIT INT TERM

    if [ "$VERSION" = "latest" ]; then
        echo "==> Resolving latest Zelo release..."
        TAG="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest" | sed 's#.*/tag/##')"
        if [ -z "$TAG" ] || [ "$TAG" = "latest" ]; then
            echo "install.sh: could not resolve latest release tag; specify --version v1.0.0 or --from-source" >&2
            exit 1
        fi
    else
        TAG="$VERSION"
    fi

    ARCHIVE="zelo-${TAG}-${TARGET}.tar.gz"
    BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

    echo "==> Downloading ${ARCHIVE} (${BASE_URL})..."
    curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMPDIR_ZELO}/${ARCHIVE}"
    curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMPDIR_ZELO}/SHA256SUMS.txt"

    EXPECTED="$(awk -v f="$ARCHIVE" '$2 == f || $2 == "*"f {print $1; exit}' "${TMPDIR_ZELO}/SHA256SUMS.txt")"
    if [ -z "$EXPECTED" ]; then
        echo "install.sh: checksum entry for ${ARCHIVE} not found in SHA256SUMS.txt" >&2
        exit 1
    fi
    ACTUAL="$(sha256_file "${TMPDIR_ZELO}/${ARCHIVE}")"
    if [ "$EXPECTED" != "$ACTUAL" ]; then
        echo "install.sh: SHA-256 checksum mismatch for ${ARCHIVE}" >&2
        echo "  expected: ${EXPECTED}" >&2
        echo "  actual:   ${ACTUAL}" >&2
        exit 1
    fi
    echo "==> Verified SHA-256: ${ACTUAL}"

    tar -xzf "${TMPDIR_ZELO}/${ARCHIVE}" -C "${TMPDIR_ZELO}"

    mkdir -p "${PREFIX}/bin" "${PREFIX}/share/zelo/runtime"
    cp "${TMPDIR_ZELO}/bin/zelo" "${PREFIX}/bin/zelo"
    chmod 0755 "${PREFIX}/bin/zelo"
    if [ -d "${TMPDIR_ZELO}/share/zelo/runtime" ]; then
        cp -R "${TMPDIR_ZELO}/share/zelo/runtime/." "${PREFIX}/share/zelo/runtime/"
    fi
}

if [ "$FROM_SOURCE" -eq 1 ]; then
    install_from_source
else
    install_prebuilt
fi

echo "==> Installed Zelo to ${PREFIX}/bin/zelo"
"${PREFIX}/bin/zelo" --version

case ":${PATH}:" in
    *":${PREFIX}/bin:"*)
        ;;
    *)
        echo ""
        echo "Add Zelo to your PATH by appending this line to your shell profile (~/.zshrc or ~/.bashrc):"
        echo "  export PATH=\"${PREFIX}/bin:\$PATH\""
        ;;
esac
