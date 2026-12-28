use cuda_std::{kernel, thread};

#[kernel]
pub unsafe fn basic(n: u32, ptr: *const u32, col: *const u32, val: *const f32, b: *const f32, c: *mut f32) {
    let n = n as usize;
    let j = thread::block_idx_x() as usize * 32 + thread::thread_idx_x() as usize;
    let i = thread::block_idx_y() as usize * 8 + thread::thread_idx_y() as usize;
    let mut s = 0.0f32;
    unsafe {
        let mut p = *ptr.add(i) as usize;
        let e = *ptr.add(i + 1) as usize;
        while p < e {
            s += *val.add(p) * *b.add(*col.add(p) as usize * n + j);
            p += 1;
        }
        *c.add(i * n + j) = s;
    }
}

#[kernel]
pub unsafe fn blocked(n: u32, ptr: *const u32, col: *const u32, val: *const f32, b: *const f32, c: *mut f32) {
    let n = n as usize;
    let i = thread::block_idx_y() as usize;
    let j = (thread::block_idx_x() as usize * 256 + thread::thread_idx_x() as usize) * 8;
    let mut acc = [0.0f32; 8];
    unsafe {
        let mut p = *ptr.add(i) as usize;
        let e = *ptr.add(i + 1) as usize;
        while p < e {
            let v = *val.add(p);
            let row = b.add(*col.add(p) as usize * n + j);
            for q in 0..8 {
                acc[q] += v * *row.add(q);
            }
            p += 1;
        }
        for q in 0..8 {
            *c.add(i * n + j + q) = acc[q];
        }
    }
}
