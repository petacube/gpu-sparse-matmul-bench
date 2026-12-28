"""usage: bench.py {cupy|jax-gpu|jax-gpu-cusparse|jax-cpu|scipy} {spmm|spgemm} files... ; spmm = CSR @ dense, spgemm = CSR @ CSR (A @ A)."""
import sys, time, numpy as np
lib, op, files = sys.argv[1], sys.argv[2], sys.argv[3:]
if lib.startswith("jax"):
    import jax; jax.config.update("jax_platforms", "cpu" if lib == "jax-cpu" else "cuda")
    jax.config.update("jax_bcoo_cusparse_lowering", lib == "jax-gpu-cusparse")  # off by default in JAX
    import jax.numpy as jnp; from jax.experimental import sparse
if lib == "cupy":
    import cupy as cp, cupyx.scipy.sparse as cps
import scipy.sparse as sp
for path in files:
    raw = np.fromfile(path, np.uint32); n, nnz = int(raw[0]), int(raw[1])
    ptr = raw[2:n + 3].astype(np.int32); col = raw[n + 3:n + 3 + nnz].astype(np.int32); val = raw[n + 3 + nnz:].view(np.float32)
    i = np.arange(n)[:, None]; j = np.arange(n)[None, :]
    b = (((i * 5 + j * 11) % 10) / 10.0).astype(np.float32) if op == "spmm" else None
    a = sp.csr_matrix((val, col, ptr), shape=(n, n))
    flops = 2.0 * nnz * n if op == "spmm" else 2.0 * float(np.diff(ptr)[col].sum())
    reps = 2 if lib in ("scipy", "jax-cpu") else 5
    try:
        if lib == "scipy":
            run = lambda: a @ (b if op == "spmm" else a)
        elif lib == "cupy":
            ga = cps.csr_matrix(a); gb = cp.asarray(b) if op == "spmm" else ga
            def run():
                c = ga @ gb; cp.cuda.Device().synchronize(); return c
        else:
            ja = sparse.BCSR((jnp.asarray(val), jnp.asarray(col), jnp.asarray(ptr)), shape=(n, n)); jb = jax.device_put(b)
            f = jax.jit(lambda a, b: a @ b)
            run = lambda: f(ja, jb).block_until_ready()
        c = run(); best = 1e30
        for _ in range(reps):
            c = None; t = time.perf_counter(); c = run(); best = min(best, time.perf_counter() - t)
        h = cp.asnumpy(c) if lib == "cupy" and op == "spmm" else c.get() if lib == "cupy" else c
        total = h.data.sum(dtype=np.float64) if sp.issparse(h) else np.asarray(h).sum(dtype=np.float64)
        extra = f"|out_nnz={h.nnz}" if op == "spgemm" else ""
        print(f"RES|{lib} {op}|{path.split('/')[-1]}|{best:.6f}|{flops / best / 1e9:.2f}|{total:.0f}{extra}", flush=True)
    except Exception as e:
        print(f"RES|{lib} {op}|{path.split('/')[-1]}|FAIL|{type(e).__name__}: {str(e).splitlines()[0][:90]}", flush=True)
