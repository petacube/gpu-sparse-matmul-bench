# CPU sparse kernels, one core. SpMM uses the GEMM idea of a register-resident block of C; SpGEMM is Gustavson's method.
from std.memory import alloc
from std.sys import argv
from std.time import perf_counter_ns

from io import Csr, FP, UP

comptime W = 8  # AVX2 f32
comptime R = 8  # vectors of C held in registers (64 columns)


def spmm(m: Csr, b: FP, c: FP):
    var n = m.n
    for i in range(n):
        var j = 0
        while j < n:
            var acc = Array[SIMD[DType.float32, W], R](fill=SIMD[DType.float32, W](0))
            for p in range(Int(m.ptr[i]), Int(m.ptr[i + 1])):
                var v = m.val[p]
                var row = b + Int(m.col[p]) * n + j
                comptime for r in range(R):
                    acc[r] = (row + r * W).unsafe_load[width=W]().fma(v, acc[r])
            comptime for r in range(R):
                (c + i * n + j + r * W).unsafe_store(acc[r])
            j += R * W


def spgemm(m: Csr) -> Tuple[Float64, Int]:
    """C = A * A: a symbolic pass sizes C, a numeric pass fills it through a dense accumulator."""
    var n = m.n
    var mark = alloc[Int](n)
    var acc = alloc[Float32](n)
    for k in range(n):
        mark[k] = -1
    var optr = alloc[Int](n + 1)
    optr[0] = 0
    for i in range(n):
        var count = 0
        for p in range(Int(m.ptr[i]), Int(m.ptr[i + 1])):
            var k = Int(m.col[p])
            for q in range(Int(m.ptr[k]), Int(m.ptr[k + 1])):
                var cc = Int(m.col[q])
                if mark[cc] != i:
                    mark[cc] = i
                    count += 1
        optr[i + 1] = optr[i] + count
    var total = optr[n]
    var ocol = alloc[UInt32](total)
    var oval = alloc[Float32](total)
    for k in range(n):
        mark[k] = -1
    var sum: Float64 = 0.0
    for i in range(n):
        var end = optr[i]
        for p in range(Int(m.ptr[i]), Int(m.ptr[i + 1])):
            var k = Int(m.col[p])
            var v = m.val[p]
            for q in range(Int(m.ptr[k]), Int(m.ptr[k + 1])):
                var cc = Int(m.col[q])
                if mark[cc] != i:
                    mark[cc] = i
                    ocol[end] = UInt32(cc)
                    end += 1
                    acc[cc] = v * m.val[q]
                else:
                    acc[cc] += v * m.val[q]
        for s in range(optr[i], end):
            oval[s] = acc[Int(ocol[s])]
            sum += Float64(oval[s])
    mark.free()
    acc.free()
    optr.free()
    ocol.free()
    oval.free()
    return (sum, total)


def main() raises:
    var args = argv()
    var op = String(args[1])
    for a in range(2, len(args)):
        var path = String(args[a])
        var m = Csr(path)
        var n = m.n
        var name = path.split("/")[len(path.split("/")) - 1]
        var best: Float64 = 1e30
        if op == "spmm":
            var b = alloc[Float32](n * n)
            var c = alloc[Float32](n * n)
            for i in range(n):
                for j in range(n):
                    b[i * n + j] = Float32((i * 5 + j * 11) % 10) / 10.0
            for _ in range(2):
                var t = perf_counter_ns()
                spmm(m, b, c)
                best = min(best, Float64(perf_counter_ns() - t) / 1e9)
            var s: Float64 = 0.0
            for x in range(n * n):
                s += Float64(c[x])
            print("RES|Mojo CPU spmm|" + String(name) + "|" + String(best) + "|" + String(2.0 * Float64(m.nnz) * Float64(n) / best / 1e9) + "|" + String(s))
            b.free()
            c.free()
        else:
            var flops: Float64 = 0.0
            for p in range(m.nnz):
                var k = Int(m.col[p])
                flops += 2.0 * Float64(Int(m.ptr[k + 1]) - Int(m.ptr[k]))
            var s: Float64 = 0.0
            for _ in range(2):
                var t = perf_counter_ns()
                var r = spgemm(m)
                best = min(best, Float64(perf_counter_ns() - t) / 1e9)
                s = r[0]
            print("RES|Mojo CPU spgemm|" + String(name) + "|" + String(best) + "|" + String(flops / best / 1e9) + "|" + String(s))
