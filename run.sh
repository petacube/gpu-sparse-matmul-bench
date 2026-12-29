#!/usr/bin/env bash
# Runs every benchmark from the repository root. Needs: Rust, pixi, Docker with the NVIDIA runtime, CUDA 12 libraries in $CUDA_LIB,
# and a Python with requirements.txt in $PY. One-core timings are pinned to core 2.
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}; CUDA_LIB=${CUDA_LIB:-/usr/local/cuda-12.6/lib64}
export LIBRARY_PATH=$CUDA_LIB LD_LIBRARY_PATH=$CUDA_LIB XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p data results && $PY gen.py data
F=$(ls data/{2048,4096,6144,8192}_{0.1,0.3,1,3,10}.bin)

(cd cudarc && cargo run --release -q -- $(for f in $F; do echo ../$f; done)) | tee results/res_cudarc.txt
(cd cubecl && cargo run --release -q -- $(for f in $F; do echo ../$f; done)) | tee results/res_cubecl.txt
docker run --rm --gpus all -v "$PWD":/root/p -w /root/p/rust-cuda ghcr.io/rust-gpu/rust-cuda-ubuntu24-cuda12:main \
  bash -c 'cargo run --release -q -- "$@"; chown -R '"$(id -u):$(id -g)"' /root/p' _ $(for f in $F; do echo ../$f; done) | grep '^RES' | tee results/res_rustcuda.txt

(cd mojo && pixi run mojo build spmm_gpu.mojo -o spmm_gpu && pixi run mojo build spmm_cpu.mojo -o spmm_cpu)
pixi run --manifest-path mojo/pixi.toml "$PWD/mojo/spmm_gpu" $F | tee results/res_mojo_gpu.txt

for lib in cupy jax-gpu jax-gpu-cusparse; do $PY bench.py $lib spmm $F; done | tee results/res_lib_gpu.txt
$PY bench_colmajor.py cupy spmm $F | tee results/res_cupyF.txt
$PY bench.py cupy spgemm $F | tee results/res_spgemm.txt

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 2 $PY bench.py scipy spgemm $F | tee -a results/res_spgemm.txt
{ taskset -c 2 $PY bench.py scipy spmm $F; taskset -c 2 $PY bench.py jax-cpu spmm $F; } | tee results/res_cpu_lib.txt
rustc --edition 2024 -C opt-level=3 -C target-cpu=native cpu/spmm.rs -o cpu/spmm
for op in spmm spgemm; do
  taskset -c 2 cpu/spmm $op $F
  taskset -c 2 pixi run --manifest-path mojo/pixi.toml "$PWD/mojo/spmm_cpu" $op $F
done | tee results/res_cpu_hand.txt
$PY plot.py
