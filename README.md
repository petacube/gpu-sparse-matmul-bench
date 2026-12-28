# Sparse matrix multiply benchmarks

CSR sparse matrices on a Quadro T1000 (Max-Q laptop GPU, 4 GB) and an Intel i7-10750H, `f32`, December 2026.
SpMM is sparse x dense (`n x n`), SpGEMM is sparse x sparse (`A x A`). Columns are `n` and the share of nonzeros.

## SpMM on the GPU, GFLOP/s (best of each language's two variants)

| Implementation | 4096 0.1% | 4096 1% | 4096 10% | 8192 0.1% | 8192 1% | 8192 10% |
|---|---|---|---|---|---|---|
| Mojo | 55 | 73 | 100 | 63 | 73 | 96 |
| CUDA C (cudarc) | 55 | 72 | 100 | 63 | 74 | 94 |
| cubecl | 57 | 73 | 98 | 63 | 75 | 94 |
| Rust-CUDA | 55 | 74 | 87 | 63 | 73 | 76 |
| cuSPARSE (CuPy) | 14 | 23 | 30 | 18 | 22 | 30 |
| JAX BCSR, default | 15 | 22 | 23 | 21 | 22 | 22 |
| JAX BCSR, cuSPARSE lowering on | 45 | 97 | 130 | 58 | 87 | 96 |

## SpMM on one CPU core, GFLOP/s

| Implementation | 4096 0.1% | 4096 1% | 4096 10% | 8192 0.1% | 8192 1% | 8192 10% |
|---|---|---|---|---|---|---|
| Rust (AVX2) | 8.0 | 8.0 | 7.8 | 7.9 | 6.8 | 5.6 |
| Mojo (SIMD) | 7.8 | 7.2 | 7.4 | 7.7 | 6.5 | 6.7 |
| SciPy | 6.3 | 8.1 | 8.2 | 7.2 | 7.7 | 8.1 |
| JAX | 3.6 | 8.1 | 9.3 | 5.4 | 8.3 | 9.1 |

## SpGEMM, seconds

| Implementation | 4096 0.1% | 4096 1% | 4096 10% | 8192 0.1% | 8192 1% | 8192 10% |
|---|---|---|---|---|---|---|
| cuSPARSE (GPU) | 0.0004 | 0.011 | out of memory | 0.0007 | 0.098 | wrong: empty result |
| Mojo, Gustavson (CPU) | 0.0003 | 0.049 | 1.65 | 0.0031 | 0.50 | 14.1 |
| SciPy (CPU) | 0.0005 | 0.053 | 1.65 | 0.0035 | 0.57 | 13.7 |
| Rust, Gustavson (CPU) | 0.0005 | 0.065 | 1.81 | 0.0034 | 0.64 | 15.2 |

## Read before quoting

- Every row has the same number of nonzeros (random columns), so the load is perfectly balanced. This favours the simple
  hand-written kernels; real matrices with uneven rows would be harder on them.
- JAX does not use cuSPARSE unless `jax_bcoo_cusparse_lowering` is set to `True`. With it on, JAX is faster than the
  hand-written kernels in three of the six cases, level in one and slower in the two at 0.1% density.
- The cuSPARSE (CuPy) row is far below JAX on the same vendor library, so it probably understates cuSPARSE. The cause has
  not been investigated (a column-major dense matrix did not change it). Do not quote it as the speed of cuSPARSE.
- Why default JAX is slower has not been investigated.
- The kernels use register blocking and SIMD; they are not claimed to be optimal. There is no hand-written GPU SpGEMM.
- No sparse routine was found in MAX's kernels, so the Mojo code is written from scratch.
- Apart from the empty cuSPARSE result, checksums agree across implementations to within `f32` rounding.

## Run

`PY=/path/to/python ./run.sh` (see the header of the script for requirements). Raw output of the published run is in `results/`.

## License

The code here is licensed under Apache 2.0 (`LICENSE`).
