mod load;
use cust::prelude::*;
use std::time::Instant;

static PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx"));

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _ctx = cust::quick_init()?;
    let module = Module::from_ptx(PTX, &[])?;
    let stream = Stream::new(StreamFlags::NON_BLOCKING, None)?;
    for path in std::env::args().skip(1) {
        let m = load::load(&path);
        let n = m.n;
        let ptr = m.ptr.as_slice().as_dbuf()?;
        let col = m.col.as_slice().as_dbuf()?;
        let val = m.val.as_slice().as_dbuf()?;
        let b = load::dense(n).as_slice().as_dbuf()?;
        let c = vec![0f32; n * n].as_slice().as_dbuf()?;
        for (name, grid, block) in [("basic", (n as u32 / 32, n as u32 / 8, 1u32), (32u32, 8u32, 1u32)), ("blocked", (n as u32 / 2048, n as u32, 1), (256, 1, 1))] {
            let f = module.get_function(name)?;
            let mut best = f64::MAX;
            for rep in 0..6 {
                let t = Instant::now();
                unsafe {
                    launch!(f<<<grid, block, 0, stream>>>(n as u32, ptr.as_device_ptr(), col.as_device_ptr(), val.as_device_ptr(), b.as_device_ptr(), c.as_device_ptr()))?;
                }
                stream.synchronize()?;
                if rep > 0 { best = best.min(t.elapsed().as_secs_f64()); }
            }
            let mut h = vec![0f32; n * n];
            c.copy_to(&mut h)?;
            let sum: f64 = h.iter().map(|&x| x as f64).sum();
            println!("RES|Rust-CUDA {name}|{}|{best:.6}|{:.2}|{sum:.0}", path.rsplit('/').next().unwrap(), 2.0 * m.nnz as f64 * n as f64 / best / 1e9);
        }
    }
    Ok(())
}
