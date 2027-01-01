#!/bin/sh
# bootstrap/bootstrap.sh — Zero-Rust / Zero-C / Zero-ObjC Self-Hosting Bootstrap (macOS + Linux)
# Usage: sh bootstrap/bootstrap.sh [--verify]
set -eu

OS="$(uname -s)"
ARCH="$(uname -m)"

find_llvm_lib() {
    if [ -n "${LLVM_DYLIB:-}" ] && [ -f "$LLVM_DYLIB" ]; then
        printf '%s\n' "$LLVM_DYLIB"
        return 0
    fi
    if [ "$OS" = "Darwin" ]; then
        for p in /opt/homebrew/opt/llvm/lib/libLLVM.dylib /usr/local/opt/llvm/lib/libLLVM.dylib; do
            if [ -f "$p" ]; then printf '%s\n' "$p"; return 0; fi
        done
    else
        for p in \
            /usr/lib/llvm-22/lib/libLLVM.so \
            /usr/lib/llvm-21/lib/libLLVM.so \
            /usr/lib/llvm-20/lib/libLLVM.so \
            /usr/lib/llvm-19/lib/libLLVM.so \
            /usr/lib/llvm-18/lib/libLLVM.so \
            /usr/lib/x86_64-linux-gnu/libLLVM-22.so.1 \
            /usr/lib/x86_64-linux-gnu/libLLVM-21.so.1 \
            /usr/lib/x86_64-linux-gnu/libLLVM-20.so.1 \
            /usr/lib/x86_64-linux-gnu/libLLVM-19.so.1 \
            /usr/lib/x86_64-linux-gnu/libLLVM-18.so.1 \
            /usr/lib/aarch64-linux-gnu/libLLVM-22.so.1 \
            /usr/lib/aarch64-linux-gnu/libLLVM-21.so.1 \
            /usr/lib/aarch64-linux-gnu/libLLVM-20.so.1 \
            /usr/lib/aarch64-linux-gnu/libLLVM-19.so.1 \
            /usr/lib/aarch64-linux-gnu/libLLVM-18.so.1 \
            /usr/lib64/libLLVM.so; do
            if [ -f "$p" ]; then printf '%s\n' "$p"; return 0; fi
        done
    fi
    return 1
}

LLVM_LIB="$(find_llvm_lib || true)"
if [ -z "$LLVM_LIB" ]; then
    echo "error: libLLVM.dylib/libLLVM.so not found (set LLVM_DYLIB=...)" >&2
    exit 1
fi

CC_BIN="${CC:-clang}"
if [ "$ARCH" = "arm64" ] || [ "$ARCH" = "aarch64" ]; then
    CPU_FLAG="-mcpu=native"
else
    CPU_FLAG="-march=native"
fi
if [ "$OS" = "Linux" ]; then
    SYS_LIBS="-lpthread -ldl -lm"
else
    SYS_LIBS="-lm"
fi

mkdir -p build build/s3
echo "[zelo bootstrap] decompressing portable LLVM IR seed bootstrap/zeloc_stage2.ll.gz..."
gzip -dc bootstrap/zeloc_stage2.ll.gz > build/stage0.ll
if grep -qE '^target triple|^  call void @dispatch_apply_f' build/stage0.ll; then
    echo "error: bootstrap/zeloc_stage2.ll.gz is non-portable (regenerate with: zeloc emit-ir --portable selfhost/zeloc.zl)" >&2
    exit 1
fi

echo "[zelo bootstrap] compiling seed -> build/zeloc_stage0 ($OS/$ARCH, $LLVM_LIB)..."
# shellcheck disable=SC2086
"$CC_BIN" -O1 -Wno-override-module "$CPU_FLAG" build/stage0.ll -o build/zeloc_stage0 "$LLVM_LIB" $SYS_LIBS

echo "[zelo bootstrap] compiling pure-Zelo bootstrapper bootstrap/bootstrap.zl -> build/bootstrap..."
./build/zeloc_stage0 build --release --no-cache bootstrap/bootstrap.zl -o build/bootstrap

./build/bootstrap "$@"
./build/zeloc --version
