#!/bin/sh
# bootstrap/bootstrap.sh — Zero-Rust / Zero-C / Zero-ObjC Self-Hosting Bootstrap
# Usage: sh bootstrap/bootstrap.sh [--verify]
set -eu

LLVM_DYLIB="${LLVM_DYLIB:-/opt/homebrew/opt/llvm/lib/libLLVM.dylib}"
if [ ! -f "$LLVM_DYLIB" ]; then
    echo "error: libLLVM.dylib not found at $LLVM_DYLIB (set LLVM_DYLIB=...)" >&2
    exit 1
fi

mkdir -p build build/s3
echo "[zelo bootstrap] decompressing bootstrap/zeloc_stage2.ll.gz..."
gzip -dc bootstrap/zeloc_stage2.ll.gz > build/stage0.ll

echo "[zelo bootstrap] compiling portable LLVM IR seed -> build/zeloc_stage0..."
clang -O1 -Wno-override-module -mcpu=native build/stage0.ll -o build/zeloc_stage0 "$LLVM_DYLIB" -lm

echo "[zelo bootstrap] compiling pure-Zelo bootstrapper bootstrap/bootstrap.zl -> build/bootstrap..."
./build/zeloc_stage0 build --release --no-cache bootstrap/bootstrap.zl -o build/bootstrap

./build/bootstrap "$@"
./build/zeloc --version
