# Sparse matrix multiply benchmarks

CSR sparse matrices on a Quadro T1000 (Max-Q laptop GPU, 4 GB) and an Intel i7-10750H, `f32`, December 2026.
SpMM is sparse x dense (`n x n`), SpGEMM is sparse x sparse (`A x A`). Columns are `n` and the share of nonzeros.

## SpMM on the GPU, GFLOP/s (best of each language's two variants)

| Implementation | 4096 0.1% | 4096 1% | 4096 10% | 8192 0.1% | 8192 1% | 8192 10% |
|---|---|---|---|---|---|---|
| Mojo | 47 | 72 | 76 | 63 | 73 | 75 |
| CUDA C (cudarc) | 46 | 72 | 76 | 63 | 74 | 76 |
| cubecl | 57 | 73 | 78 | 63 | 75 | 78 |
| Rust-CUDA | 46 | 73 | 79 | 63 | 73 | 76 |
| cuSPARSE (CuPy) | 17 | 23 | 33 | 18 | 22 | 32 |
| JAX BCSR, default | 19 | 22 | 23 | 21 | 22 | 22 |
| JAX BCSR, cuSPARSE lowering on | 51 | 103 | 132 | 59 | 88 | 96 |

## SpMM on one CPU core, GFLOP/s

| Implementation | 4096 0.1% | 4096 1% | 4096 10% | 8192 0.1% | 8192 1% | 8192 10% |
|---|---|---|---|---|---|---|
| Rust (AVX2) | 7.2 | 5.8 | 7.0 | 7.7 | 7.2 | 6.3 |
| Mojo (SIMD) | 8.5 | 8.2 | 8.1 | 8.5 | 7.8 | 6.9 |
| SciPy | 6.2 | 7.8 | 7.9 | 6.8 | 7.6 | 7.3 |
| JAX | 3.8 | 7.8 | 9.5 | 5.3 | 7.8 | 7.2 |

## SpGEMM, seconds

| Implementation | 4096 0.1% | 4096 1% | 4096 10% | 8192 0.1% | 8192 1% | 8192 10% |
|---|---|---|---|---|---|---|
| cuSPARSE (GPU) | 0.0004 | 0.010 | out of memory | 0.0007 | 0.085 | wrong: empty result |
| Mojo, Gustavson (CPU) | 0.0006 | 0.060 | 1.83 | 0.0035 | 0.48 | 15.3 |
| SciPy (CPU) | 0.0009 | 0.067 | 1.90 | 0.0047 | 0.60 | 14.5 |
| Rust, Gustavson (CPU) | 0.0009 | 0.083 | 1.87 | 0.0044 | 0.65 | 15.9 |

## Read before quoting

- The number of nonzeros in each row is random, uniform from 0 to twice `n` x density (random columns). This is mild
  imbalance: no row has more than twice the average. Matrices with a few very dense rows were not tested.
- The GPU table takes the best of each language's two kernels, which hides an effect of uneven rows. At 10% density the
  one-thread-per-element kernel is slower than in the earlier equal-rows run (CUDA C: 100 to 73 GFLOP/s at n=4096), while
  the register-blocked one, where a whole thread block works on one row, did not change (76). Threads of one block waiting
  for the longest of their rows is the likely reason (not profiled).
- CPU timings differ by up to about 30% between runs on this laptop, so small gaps in the CPU tables mean little.
- JAX does not use cuSPARSE unless `jax_bcoo_cusparse_lowering` is set to `True`. With it on, JAX is faster than the
  hand-written kernels in four of the six cases and slower in the two at 0.1% density.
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
