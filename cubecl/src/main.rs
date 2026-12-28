mod load;
use cubecl::cuda::{CudaDevice, CudaRuntime};
use cubecl::prelude::*;
use std::time::Instant;

#[cube(launch)]
fn basic(ptr: &Array<u32>, col: &Array<u32>, val: &Array<f32>, b: &Array<f32>, c: &mut Array<f32>, n: u32) {
    let j = CUBE_POS_X * 32 + UNIT_POS_X;
    let i = CUBE_POS_Y * 8 + UNIT_POS_Y;
    let mut s = 0.0f32;
    for p in ptr[i as usize]..ptr[(i + 1) as usize] {
        s += val[p as usize] * b[(col[p as usize] * n + j) as usize];
    }
    c[(i * n + j) as usize] = s;
}

#[cube(launch)]
fn blocked(ptr: &Array<u32>, col: &Array<u32>, val: &Array<f32>, b: &Array<f32>, c: &mut Array<f32>, n: u32) {
    let i = CUBE_POS_Y;
    let j = (CUBE_POS_X * 256 + UNIT_POS_X) * 8;
    let mut acc = Array::<f32>::new(8usize);
    #[unroll]
    for q in 0..8u32 {
        acc[q as usize] = 0.0f32;
    }
    for p in ptr[i as usize]..ptr[(i + 1) as usize] {
        let v = val[p as usize];
        let base = col[p as usize] * n + j;
        #[unroll]
        for q in 0..8u32 {
            acc[q as usize] += v * b[(base + q) as usize];
        }
    }
    #[unroll]
    for q in 0..8u32 {
        c[(i * n + j + q) as usize] = acc[q as usize];
    }
}

fn main() {
    let client = CudaRuntime::client(&CudaDevice::new(0));
    for path in std::env::args().skip(1) {
        let m = load::load(&path);
        let n = m.n;
        let nu = n as u32;
        let ptr = client.create_from_slice(u32::as_bytes(&m.ptr));
        let col = client.create_from_slice(u32::as_bytes(&m.col));
        let val = client.create_from_slice(f32::as_bytes(&m.val));
        let b = client.create_from_slice(f32::as_bytes(&load::dense(n)));
        for name in ["basic", "blocked"] {
            let c = client.empty(n * n * 4);
            let launch = || unsafe {
                let p = ArrayArg::from_raw_parts(ptr.clone(), n + 1);
                let co = ArrayArg::from_raw_parts(col.clone(), m.nnz);
                let v = ArrayArg::from_raw_parts(val.clone(), m.nnz);
                let bb = ArrayArg::from_raw_parts(b.clone(), n * n);
                let cc = ArrayArg::from_raw_parts(c.clone(), n * n);
                if name == "basic" {
                    basic::launch::<CudaRuntime>(&client, CubeCount::Static(nu / 32, nu / 8, 1), CubeDim::new_2d(32, 8), p, co, v, bb, cc, nu);
                } else {
                    blocked::launch::<CudaRuntime>(&client, CubeCount::Static(nu / 2048, nu, 1), CubeDim::new_1d(256), p, co, v, bb, cc, nu);
                }
            };
            let mut best = f64::MAX;
            for rep in 0..6 {
                let t = Instant::now();
                launch();
                cubecl::future::block_on(client.sync()).unwrap();
                if rep > 0 { best = best.min(t.elapsed().as_secs_f64()); }
            }
            let bytes = client.read_one(c).unwrap();
            let sum: f64 = f32::from_bytes(&bytes).iter().map(|&x| x as f64).sum();
            println!("RES|cubecl {name}|{}|{best:.6}|{:.2}|{sum:.0}", path.rsplit('/').next().unwrap(), 2.0 * m.nnz as f64 * n as f64 / best / 1e9);
        }
    }
}
