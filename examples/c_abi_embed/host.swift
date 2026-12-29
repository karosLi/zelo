// examples/c_abi_embed/host.swift
// Zero-copy Swift host embedding a Zelo C ABI library (`libzelo_embed.dylib`)
// via `--emit-swift` bindings over 16 KiB VM-page-aligned Apple Silicon Unified Memory
// (CPU SoA `table Particles` + Metal 4 GPU `saxpy_gpu` + CPU `dot_slice_cpu`).
//
// Usage:
//   zelo build --lib --release examples/c_abi_embed/kernel.zl \
//       -o /tmp/libzelo_embed.dylib --emit-swift /tmp/zelo_swift
//   swiftc -O -I /tmp/zelo_swift -L /tmp -lzelo_embed -Xlinker -rpath -Xlinker /tmp \
//       /tmp/zelo_swift/ZeloBindings.swift examples/c_abi_embed/host.swift -o /tmp/swift_host
//   /tmp/swift_host

import Foundation

@main
enum ZeloSwiftHost {
    static func main() {
        let count = 8192 // 32 KiB per f32 buffer = 2 Apple Silicon 16 KiB VM pages
        let n = Int64(count)
        let dt: Float = 0.25
        let alpha: Float = 2.5

        zeloInit()

        let px = ZeloUnifiedBuffer<Float>(count: count)
        let py = ZeloUnifiedBuffer<Float>(count: count)
        let pvx = ZeloUnifiedBuffer<Float>(count: count)
        let pvy = ZeloUnifiedBuffer<Float>(count: count)
        let sx = ZeloUnifiedBuffer<Float>(count: count)
        let sy = ZeloUnifiedBuffer<Float>(count: count)

        guard px.is16kAligned, py.is16kAligned, pvx.is16kAligned,
              pvy.is16kAligned, sx.is16kAligned, sy.is16kAligned else {
            fputs("SWIFT_HOST_FAIL: ZeloUnifiedBuffer was not 16 KiB aligned\n", stderr)
            exit(1)
        }

        // Populate Unified Memory directly in-place via zero-copy `mutableBuffer`
        let bx = px.mutableBuffer
        let by = py.mutableBuffer
        let bvx = pvx.mutableBuffer
        let bvy = pvy.mutableBuffer
        let bsx = sx.mutableBuffer
        let bsy = sy.mutableBuffer

        for i in 0..<count {
            bx[i] = Float(i & 63) * 0.25
            by[i] = Float(i & 31) * 0.5
            bvx[i] = Float((i & 15) - 8) * 0.5
            bvy[i] = Float((i % 13) - 6) * 0.25
            bsx[i] = Float((i % 7) - 3) * 0.5
            bsy[i] = Float((i % 5) - 2) * 0.25
        }

        let origPx = px.pointer
        let origPy = py.pointer
        let origPvx = pvx.pointer
        let origPvy = pvy.pointer
        let origSx = sx.pointer
        let origSy = sy.pointer

        var particles = ZeloTable_Particles.fromColumns(x: px, y: py, vx: pvx, vy: pvy)
        let sliceX = sx.asZeloSlice()
        var sliceY = sy.asZeloSlice()

        let t0 = DispatchTime.now().uptimeNanoseconds
        let stepped = step_particles_cpu(&particles, dt)
        let t1 = DispatchTime.now().uptimeNanoseconds
        let gpuN = saxpy_gpu(&sliceY, sliceX, alpha, n)
        zeloGpuSync()
        let t2 = DispatchTime.now().uptimeNanoseconds
        let dotGot = dot_slice_cpu(sliceX, sliceY)
        let t3 = DispatchTime.now().uptimeNanoseconds

        guard stepped == n && gpuN == n else {
            fputs("SWIFT_HOST_FAIL: unexpected counts stepped=\(stepped) gpu_n=\(gpuN)\n", stderr)
            exit(1)
        }

        guard particles.x == origPx, particles.y == origPy,
              particles.vx == origPvx, particles.vy == origPvy,
              particles.len == n, particles.cap == n,
              sliceX.data == origSx, sliceY.data == origSy,
              sliceX.len == n, sliceY.len == n else {
            fputs("SWIFT_HOST_FAIL: descriptor pointers or lengths mutated\n", stderr)
            exit(1)
        }

        var maxErr: Float = 0.0
        var dotRef: Float = 0.0
        for i in 0..<count {
            let expX = Float(i & 63) * 0.25 + Float((i & 15) - 8) * 0.5 * dt
            let expY = Float(i & 31) * 0.5 + Float((i % 13) - 6) * 0.25 * dt
            maxErr = max(maxErr, abs(bx[i] - expX))
            maxErr = max(maxErr, abs(by[i] - expY))

            let initSx = Float((i % 7) - 3) * 0.5
            let initSy = Float((i % 5) - 2) * 0.25
            let expSy = alpha * initSx + initSy
            maxErr = max(maxErr, abs(bsy[i] - expSy))
            dotRef += initSx * expSy
        }

        maxErr = max(maxErr, abs(dotGot - dotRef))
        guard dotGot.isFinite && maxErr <= 1e-4 else {
            fputs("SWIFT_HOST_FAIL: numerical mismatch dot_got=\(dotGot) dot_ref=\(dotRef) max_err=\(maxErr)\n", stderr)
            exit(1)
        }

        // Deterministically free Unified Memory buffers and verify `isFreed`
        for buf in [px, py, pvx, pvy, sx, sy] {
            buf.free()
            guard buf.isFreed && buf.address == 0 else {
                fputs("SWIFT_HOST_FAIL: ZeloUnifiedBuffer failed to free Unified Memory\n", stderr)
                exit(1)
            }
        }

        let cpuUs = Double(t1 - t0) / 1000.0
        let gpuUs = Double(t2 - t1) / 1000.0
        let dotUs = Double(t3 - t2) / 1000.0
        let totalUs = Double(t3 - t0) / 1000.0

        print(
            String(
                format: "SWIFT_HOST_OK n=%lld stepped=%lld gpu_n=%lld dot=%.6f max_err=%.6e zero_copy=1 aligned_16k=1 cpu_us=%.2f gpu_us=%.2f dot_us=%.2f total_us=%.2f",
                n, stepped, gpuN, Double(dotGot), Double(maxErr), cpuUs, gpuUs, dotUs, totalUs
            )
        )
    }
}
