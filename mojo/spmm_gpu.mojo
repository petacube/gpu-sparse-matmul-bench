# Sparse (CSR) x dense on the GPU; MAX has no sparse kernel, so these are written from scratch.
from std.sys import argv
from std.time import perf_counter_ns
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext

from io import Csr


def basic(n: Int32, ptr: UnsafePointer[UInt32, MutUntrackedOrigin], col: UnsafePointer[UInt32, MutUntrackedOrigin], val: UnsafePointer[Float32, MutUntrackedOrigin], b: UnsafePointer[Float32, MutUntrackedOrigin], c: UnsafePointer[Float32, MutUntrackedOrigin]):
    var nn = Int(n)
    var j = Int(block_idx.x) * 32 + Int(thread_idx.x)
    var i = Int(block_idx.y) * 8 + Int(thread_idx.y)
    var s: Float32 = 0.0
    for p in range(Int(ptr.unsafe_offset(i)[]), Int(ptr.unsafe_offset(i + 1)[])):
        s += val.unsafe_offset(p)[] * b.unsafe_offset(Int(col.unsafe_offset(p)[]) * nn + j)[]
    c.unsafe_offset(i * nn + j)[] = s


def blocked(n: Int32, ptr: UnsafePointer[UInt32, MutUntrackedOrigin], col: UnsafePointer[UInt32, MutUntrackedOrigin], val: UnsafePointer[Float32, MutUntrackedOrigin], b: UnsafePointer[Float32, MutUntrackedOrigin], c: UnsafePointer[Float32, MutUntrackedOrigin]):
    var nn = Int(n)
    var i = Int(block_idx.y)
    var j = (Int(block_idx.x) * 256 + Int(thread_idx.x)) * 8
    var acc = Array[Float32, 8](fill=0.0)
    for p in range(Int(ptr.unsafe_offset(i)[]), Int(ptr.unsafe_offset(i + 1)[])):
        var v = val.unsafe_offset(p)[]
        var base = Int(col.unsafe_offset(p)[]) * nn + j
        comptime for q in range(8):
            acc[q] += v * b.unsafe_offset(base + q)[]
    comptime for q in range(8):
        c.unsafe_offset(i * nn + j + q)[] = acc[q]


def main() raises:
    var args = argv()
    with DeviceContext() as ctx:
        for a in range(1, len(args)):
            var path = String(args[a])
            var m = Csr(path)
            var n = m.n
            var name = path.split("/")[len(path.split("/")) - 1]
            var ptr = ctx.enqueue_create_buffer[DType.uint32](n + 1)
            var col = ctx.enqueue_create_buffer[DType.uint32](m.nnz)
            var val = ctx.enqueue_create_buffer[DType.float32](m.nnz)
            var bd = ctx.enqueue_create_buffer[DType.float32](n * n)
            var cd = ctx.enqueue_create_buffer[DType.float32](n * n)
            var bh = ctx.enqueue_create_host_buffer[DType.float32](n * n)
            var ch = ctx.enqueue_create_host_buffer[DType.float32](n * n)
            ctx.synchronize()
            for i in range(n):
                for j in range(n):
                    bh.unsafe_ptr()[i * n + j] = Float32((i * 5 + j * 11) % 10) / 10.0
            ctx.enqueue_copy(ptr, m.ptr)
            ctx.enqueue_copy(col, m.col)
            ctx.enqueue_copy(val, m.val)
            ctx.enqueue_copy(bd, bh)
            ctx.synchronize()
            for kind in range(2):
                var best: Float64 = 1e30
                for rep in range(6):
                    var t = perf_counter_ns()
                    if kind == 0:
                        ctx.enqueue_function[basic](Int32(n), ptr, col, val, bd, cd, grid_dim=(n // 32, n // 8), block_dim=(32, 8))
                    else:
                        ctx.enqueue_function[blocked](Int32(n), ptr, col, val, bd, cd, grid_dim=(n // 2048, n), block_dim=256)
                    ctx.synchronize()
                    if rep > 0:
                        best = min(best, Float64(perf_counter_ns() - t) / 1e9)
                ctx.enqueue_copy(ch, cd)
                ctx.synchronize()
                var s: Float64 = 0.0
                for x in range(n * n):
                    s += Float64(ch.unsafe_ptr()[x])
                var label = "Mojo GPU basic" if kind == 0 else "Mojo GPU blocked"
                print("RES|" + label + "|" + String(name) + "|" + String(best) + "|" + String(2.0 * Float64(m.nnz) * Float64(n) / best / 1e9) + "|" + String(s))
