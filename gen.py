"""Random CSR matrices with the same number of nonzeros in every row. File: u32 n, u32 nnz, u32 indptr[n+1], u32 col[nnz], f32 val[nnz]."""
import sys, numpy as np
out = sys.argv[1]
for n in (4096, 8192):
    for tag, d in (("0.1", 0.001), ("1", 0.01), ("10", 0.1)):
        k = max(1, round(n * d)); rng = np.random.default_rng(1)
        col = np.concatenate([np.sort(rng.choice(n, k, replace=False)) for _ in range(n)]).astype(np.uint32)
        row = np.repeat(np.arange(n), k)
        val = (((row + 3 * col) % 10 + 1) / 10.0).astype(np.float32)
        with open(f"{out}/{n}_{tag}.bin", "wb") as f:
            np.array([n, n * k], np.uint32).tofile(f); (np.arange(n + 1, dtype=np.uint32) * k).tofile(f); col.tofile(f); val.tofile(f)
