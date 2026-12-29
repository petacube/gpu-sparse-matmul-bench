# Sparse matrix multiply benchmarks

CSR sparse matrices on a Quadro T1000 (Max-Q laptop GPU, 4 GB) and an Intel i7-10750H, `f32`, December 2026.
SpMM is sparse x dense (`n x n`), SpGEMM is sparse x sparse (`A x A`). Columns are `n` and the share of nonzeros.

The tables show part of the sweep. The graphs cover all of it: n = 2048, 4096, 6144, 8192 at 0.1, 0.3, 1, 3 and 10%
nonzeros. In the GPU graphs, "best hand-written" is the fastest of the eight Mojo, CUDA C, cubecl and Rust-CUDA kernels.
Gaps in the SpGEMM graphs are cuSPARSE running out of memory or returning an empty result.

## SpMM on the GPU, GFLOP/s (best of each language's two variants)

| Implementation | 4096 0.1% | 4096 1% | 4096 10% | 8192 0.1% | 8192 1% | 8192 10% |
|---|---|---|---|---|---|---|
| Mojo | 58 | 71 | 75 | 62 | 72 | 75 |
| CUDA C (cudarc) | 58 | 72 | 76 | 63 | 73 | 75 |
| cubecl | 56 | 72 | 78 | 63 | 75 | 77 |
| Rust-CUDA | 58 | 72 | 78 | 63 | 73 | 75 |
| cuSPARSE (CuPy) | 17 | 23 | 32 | 17 | 22 | 31 |
| JAX BCSR, default | 19 | 22 | 23 | 21 | 22 | 22 |
| JAX BCSR, cuSPARSE lowering on | 48 | 103 | 130 | 58 | 87 | 95 |

![SpMM on the GPU against n](figures/spmm_gpu_vs_n.png)

![SpMM on the GPU against density](figures/spmm_gpu_vs_density.png)

## SpMM on one CPU core, GFLOP/s

| Implementation | 4096 0.1% | 4096 1% | 4096 10% | 8192 0.1% | 8192 1% | 8192 10% |
|---|---|---|---|---|---|---|
| Rust (AVX2) | 6.3 | 5.1 | 5.1 | 6.2 | 5.4 | 4.8 |
| Mojo (SIMD) | 6.2 | 6.2 | 6.0 | 5.9 | 5.9 | 5.2 |
| SciPy | 4.4 | 5.6 | 4.1 | 3.6 | 4.0 | 3.9 |
| JAX | 2.1 | 4.5 | 6.4 | 3.6 | 5.6 | 6.3 |

![SpMM on one CPU core against n](figures/spmm_cpu_vs_n.png)

![SpMM on one CPU core against density](figures/spmm_cpu_vs_density.png)

## SpGEMM, seconds

| Implementation | 4096 0.1% | 4096 1% | 4096 10% | 8192 0.1% | 8192 1% | 8192 10% |
|---|---|---|---|---|---|---|
| cuSPARSE (GPU) | 0.0004 | 0.011 | out of memory | 0.0008 | 0.086 | wrong: empty result |
| Mojo, Gustavson (CPU) | 0.0012 | 0.11 | 3.27 | 0.0043 | 0.56 | 18.0 |
| SciPy (CPU) | 0.0011 | 0.090 | 2.50 | 0.0083 | 0.75 | 19.8 |
| Rust, Gustavson (CPU) | 0.0009 | 0.098 | 2.79 | 0.0067 | 1.09 | 20.3 |

![SpGEMM time against n](figures/spgemm_vs_n.png)

![SpGEMM time against density](figures/spgemm_vs_density.png)

## Read before quoting

- The number of nonzeros in each row is random, uniform from 0 to twice `n` x density (random columns). This is mild
  imbalance: no row has more than twice the average. Matrices with a few very dense rows were not tested.
- The GPU table takes the best of each language's two kernels, which hides an effect of uneven rows. At 10% density the
  one-thread-per-element kernel is slower than in an earlier equal-rows run (CUDA C: 100 to 72 GFLOP/s at n=4096), while
  the register-blocked one, where a whole thread block works on one row, did not change (76). Threads of one block waiting
  for the longest of their rows is the likely reason (not profiled).
- **CPU timings are approximate.** Other jobs were running on the machine (load average median 5.9, peak 7.9, on 12
  threads). The same matrix has differed by up to 1.8x between runs, so do not rank the CPU codes on small gaps.
- JAX does not use cuSPARSE unless `jax_bcoo_cusparse_lowering` is set to `True`. With it on, JAX is faster than the
  best hand-written kernel at 1% density and above at every size, slower at 0.1% at every size, and close at 0.3%.
- The cuSPARSE (CuPy) row is far below JAX on the same vendor library, so it probably understates cuSPARSE. The cause has
  not been investigated (a column-major dense matrix did not change it). Do not quote it as the speed of cuSPARSE.
- Why default JAX is slower has not been investigated.
- The kernels use register blocking and SIMD; they are not claimed to be optimal. There is no hand-written GPU SpGEMM.
- No sparse routine was found in MAX's kernels, so the Mojo code is written from scratch.
- Apart from the empty cuSPARSE result, checksums agree across implementations to within `f32` rounding.

## Run

`PY=/path/to/python ./run.sh` (see the header of the script for requirements). Raw output of the published run is in `results/`, and
`python plot.py` redraws `figures/` from it.

## License

The code here is licensed under Apache 2.0 (`LICENSE`).
