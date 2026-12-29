#!/usr/bin/env python3
"""examples/c_abi_embed/host.py

Zero-copy Python 3 host embedding a Zelo C ABI library (`libzelo_embed.dylib`)
via `--emit-python` bindings over 16 KiB VM-page-aligned Apple Silicon Unified Memory
(CPU SoA `table Particles` + Metal 4 GPU `saxpy_gpu` + CPU `dot_slice_cpu`).

Usage:
    zelo build --lib --release examples/c_abi_embed/kernel.zl \
        -o /tmp/libzelo_embed.dylib --emit-python /tmp/zelo_embed.py
    python3 examples/c_abi_embed/host.py /tmp/zelo_embed.py
"""

from __future__ import annotations

import ctypes
import importlib.util
import math
import sys
import time
from pathlib import Path


def _load_bindings(bindings_path: Path):
    spec = importlib.util.spec_from_file_location("zelo_embed", str(bindings_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load Python bindings from {bindings_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["zelo_embed"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    if len(sys.argv) > 1:
        bindings_file = Path(sys.argv[1]).resolve()
    else:
        bindings_file = Path(__file__).resolve().parent / "zelo_embed.py"

    zb = _load_bindings(bindings_file)
    zb.zelo_init()

    n = 8192  # 32 KiB per f32 buffer = 2 Apple Silicon 16 KiB VM pages
    dt = 0.25
    alpha = 2.5

    with (
        zb.UnifiedArray(n, "f32") as px,
        zb.UnifiedArray(n, "f32") as py,
        zb.UnifiedArray(n, "f32") as pvx,
        zb.UnifiedArray(n, "f32") as pvy,
        zb.UnifiedArray(n, "f32") as sx,
        zb.UnifiedArray(n, "f32") as sy,
    ):
        arrays = (px, py, pvx, pvy, sx, sy)
        if not all(a.is_16k_aligned for a in arrays):
            print("PYTHON_HOST_FAIL: UnifiedArray buffer not 16 KiB aligned", file=sys.stderr)
            return 1

        # Populate via zero-copy `memoryview` directly into 16 KiB-aligned Unified Memory
        mv_px = px.memoryview()
        mv_py = py.memoryview()
        mv_pvx = pvx.memoryview()
        mv_pvy = pvy.memoryview()
        mv_sx = sx.memoryview()
        mv_sy = sy.memoryview()

        for i in range(n):
            mv_px[i] = float(i & 63) * 0.25
            mv_py[i] = float(i & 31) * 0.5
            mv_pvx[i] = float((i & 15) - 8) * 0.5
            mv_pvy[i] = float((i % 13) - 6) * 0.25
            mv_sx[i] = float((i % 7) - 3) * 0.5
            mv_sy[i] = float((i % 5) - 2) * 0.25

        orig_ptrs = (px.ptr, py.ptr, pvx.ptr, pvy.ptr, sx.ptr, sy.ptr)

        particles = zb.ZeloTable_Particles.from_columns(px, py, pvx, pvy)
        slice_x = sx.as_slice()
        slice_y = sy.as_slice()

        t0 = time.perf_counter_ns()
        stepped = zb.step_particles_cpu(particles, dt)
        t1 = time.perf_counter_ns()
        gpu_n = zb.saxpy_gpu(slice_y, slice_x, alpha, n)
        zb.gpu_sync()
        t2 = time.perf_counter_ns()
        dot_got = zb.dot_slice_cpu(slice_x, slice_y)
        t3 = time.perf_counter_ns()

        if stepped != n or gpu_n != n:
            print(
                f"PYTHON_HOST_FAIL: unexpected counts stepped={stepped} gpu_n={gpu_n}",
                file=sys.stderr,
            )
            return 1

        after_ptrs = (
            ctypes.cast(particles.x, ctypes.c_void_p).value,
            ctypes.cast(particles.y, ctypes.c_void_p).value,
            ctypes.cast(particles.vx, ctypes.c_void_p).value,
            ctypes.cast(particles.vy, ctypes.c_void_p).value,
            ctypes.cast(slice_x.data, ctypes.c_void_p).value,
            ctypes.cast(slice_y.data, ctypes.c_void_p).value,
        )
        if after_ptrs != orig_ptrs or particles.len != n or slice_x.len != n or slice_y.len != n:
            print("PYTHON_HOST_FAIL: zero-copy descriptor pointer mutated", file=sys.stderr)
            return 1

        max_err = 0.0
        dot_ref = 0.0
        for i in range(n):
            exp_x = float(i & 63) * 0.25 + float((i & 15) - 8) * 0.5 * dt
            exp_y = float(i & 31) * 0.5 + float((i % 13) - 6) * 0.25 * dt
            max_err = max(max_err, abs(mv_px[i] - exp_x), abs(mv_py[i] - exp_y))

            init_sx = float((i % 7) - 3) * 0.5
            init_sy = float((i % 5) - 2) * 0.25
            exp_sy = alpha * init_sx + init_sy
            max_err = max(max_err, abs(mv_sy[i] - exp_sy))
            dot_ref += init_sx * exp_sy

        # Release memoryviews before exiting context manager so Unified Memory closes cleanly
        del mv_px, mv_py, mv_pvx, mv_pvy, mv_sx, mv_sy

        dot_err = abs(dot_got - dot_ref)
        max_err = max(max_err, dot_err)
        if not math.isfinite(dot_got) or max_err > 1e-4:
            print(
                f"PYTHON_HOST_FAIL: numerical mismatch dot_got={dot_got:.6f} dot_ref={dot_ref:.6f} max_err={max_err:.6e}",
                file=sys.stderr,
            )
            return 1

    # Verify deterministic Unified Memory deallocation on context exit
    if any(a.ptr != 0 for a in (px, py, pvx, pvy, sx, sy)):
        print("PYTHON_HOST_FAIL: UnifiedArray leaked after context exit", file=sys.stderr)
        return 1

    cpu_us = (t1 - t0) / 1000.0
    gpu_us = (t2 - t1) / 1000.0
    dot_us = (t3 - t2) / 1000.0
    total_us = (t3 - t0) / 1000.0
    print(
        f"PYTHON_HOST_OK n={n} stepped={stepped} gpu_n={gpu_n} dot={dot_got:.6f} "
        f"max_err={max_err:.6e} zero_copy=1 aligned_16k=1 "
        f"cpu_us={cpu_us:.2f} gpu_us={gpu_us:.2f} dot_us={dot_us:.2f} total_us={total_us:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
