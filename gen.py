"""Random CSR matrices; each row's nonzero count is uniform on 0..2nd, so the mean is n * density.
File: u32 n, u32 nnz, u32 indptr[n+1], u32 col[nnz], f32 val[nnz]."""
import sys, numpy as np
out = sys.argv[1]
for n in (2048, 4096, 6144, 8192):
    for tag, d in (("0.1", 0.001), ("0.3", 0.003), ("1", 0.01), ("3", 0.03), ("10", 0.1)):
        rng = np.random.default_rng(1)
        counts = rng.integers(0, 2 * max(1, round(n * d)) + 1, n)
        col = np.concatenate([np.sort(rng.choice(n, c, replace=False)) for c in counts]).astype(np.uint32)
        row = np.repeat(np.arange(n), counts)
        val = (((row + 3 * col) % 10 + 1) / 10.0).astype(np.float32)
        ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32)
        with open(f"{out}/{n}_{tag}.bin", "wb") as f:
            np.array([n, len(col)], np.uint32).tofile(f); ptr.tofile(f); col.tofile(f); val.tofile(f)
