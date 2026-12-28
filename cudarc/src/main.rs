mod load;
use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const SRC: &str = r#"
// one thread per output element
extern "C" __global__ void basic(int n, const unsigned* __restrict__ ptr, const unsigned* __restrict__ col,
                                 const float* __restrict__ val, const float* __restrict__ B, float* C) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    float s = 0.f;
    for (unsigned p = ptr[i], e = ptr[i + 1]; p < e; ++p) s += val[p] * B[(size_t)col[p] * n + j];
    C[(size_t)i * n + j] = s;
}
// each thread keeps 8 columns of one row in registers, so each nonzero is read once per 8 columns
extern "C" __global__ void blocked(int n, const unsigned* __restrict__ ptr, const unsigned* __restrict__ col,
                                   const float* __restrict__ val, const float* __restrict__ B, float* C) {
    int i = blockIdx.y;
    int j = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    float acc[8] = {0.f};
    for (unsigned p = ptr[i], e = ptr[i + 1]; p < e; ++p) {
        const float v = val[p];
        const float* row = B + (size_t)col[p] * n + j;
        #pragma unroll
        for (int q = 0; q < 8; ++q) acc[q] += v * row[q];
    }
    #pragma unroll
    for (int q = 0; q < 8; ++q) C[(size_t)i * n + j + q] = acc[q];
}
"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(compile_ptx_with_opts(SRC, CompileOptions { arch: Some("sm_75"), ..Default::default() })?)?;
    for path in std::env::args().skip(1) {
        let m = load::load(&path);
        let n = m.n;
        let ptr = stream.clone_htod(&m.ptr)?;
        let col = stream.clone_htod(&m.col)?;
        let val = stream.clone_htod(&m.val)?;
        let b = stream.clone_htod(&load::dense(n))?;
        let mut c: CudaSlice<f32> = stream.alloc_zeros(n * n)?;
        let ni = n as i32;
        for (name, grid, block) in [("basic", (n as u32 / 32, n as u32 / 8, 1), (32, 8, 1)), ("blocked", (n as u32 / 2048, n as u32, 1), (256, 1, 1))] {
            let f = module.load_function(name)?;
            let mut best = f64::MAX;
            for rep in 0..6 {
                let t = Instant::now();
                let mut l = stream.launch_builder(&f);
                l.arg(&ni).arg(&ptr).arg(&col).arg(&val).arg(&b).arg(&mut c);
                unsafe { l.launch(LaunchConfig { grid_dim: grid, block_dim: block, shared_mem_bytes: 0 }) }?;
                stream.synchronize()?;
                if rep > 0 { best = best.min(t.elapsed().as_secs_f64()); }
            }
            let mut h = vec![0f32; n * n];
            stream.memcpy_dtoh(&c, &mut h)?;
            let sum: f64 = h.iter().map(|&x| x as f64).sum();
            println!("RES|CUDA C {name}|{}|{best:.6}|{:.2}|{sum:.0}", path.rsplit('/').next().unwrap(), 2.0 * m.nnz as f64 * n as f64 / best / 1e9);
        }
    }
    Ok(())
}
