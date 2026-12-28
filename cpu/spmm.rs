// One core. SpMM with a register-resident block of 64 columns of C (AVX2 + FMA); SpGEMM by Gustavson's method.
mod load;
use std::arch::x86_64::*;
use std::time::Instant;

#[target_feature(enable = "avx2,fma")]
unsafe fn spmm(m: &load::Csr, b: &[f32], c: &mut [f32]) {
    let n = m.n;
    for i in 0..n {
        for j in (0..n).step_by(64) {
            unsafe {
                let mut acc = [_mm256_setzero_ps(); 8];
                for p in m.ptr[i] as usize..m.ptr[i + 1] as usize {
                    let v = _mm256_set1_ps(m.val[p]);
                    let row = b.as_ptr().add(m.col[p] as usize * n + j);
                    for r in 0..8 {
                        acc[r] = _mm256_fmadd_ps(v, _mm256_loadu_ps(row.add(r * 8)), acc[r]);
                    }
                }
                for r in 0..8 {
                    _mm256_storeu_ps(c.as_mut_ptr().add(i * n + j + r * 8), acc[r]);
                }
            }
        }
    }
}

fn spgemm(m: &load::Csr) -> (f64, usize) {
    let n = m.n;
    let row = |i: usize| m.ptr[i] as usize..m.ptr[i + 1] as usize;
    let mut mark = vec![usize::MAX; n];
    let mut optr = vec![0usize; n + 1];
    for i in 0..n {
        let mut count = 0;
        for p in row(i) {
            for q in row(m.col[p] as usize) {
                let c = m.col[q] as usize;
                if mark[c] != i {
                    mark[c] = i;
                    count += 1;
                }
            }
        }
        optr[i + 1] = optr[i] + count;
    }
    let mut ocol = vec![0u32; optr[n]];
    let mut oval = vec![0f32; optr[n]];
    let mut acc = vec![0f32; n];
    mark.fill(usize::MAX);
    let mut sum = 0.0f64;
    for i in 0..n {
        let mut end = optr[i];
        for p in row(i) {
            let v = m.val[p];
            for q in row(m.col[p] as usize) {
                let c = m.col[q] as usize;
                if mark[c] != i {
                    mark[c] = i;
                    ocol[end] = c as u32;
                    end += 1;
                    acc[c] = v * m.val[q];
                } else {
                    acc[c] += v * m.val[q];
                }
            }
        }
        for s in optr[i]..end {
            oval[s] = acc[ocol[s] as usize];
            sum += oval[s] as f64;
        }
    }
    (sum, optr[n])
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    for path in &args[1..] {
        let m = load::load(path);
        let n = m.n;
        let name = path.rsplit('/').next().unwrap();
        let mut best = f64::MAX;
        if args[0] == "spmm" {
            let b = load::dense(n);
            let mut c = vec![0f32; n * n];
            for _ in 0..2 {
                let t = Instant::now();
                unsafe { spmm(&m, std::hint::black_box(&b), &mut c) };
                best = best.min(t.elapsed().as_secs_f64());
            }
            let s: f64 = c.iter().map(|&x| x as f64).sum();
            println!("RES|Rust CPU spmm|{name}|{best:.6}|{:.2}|{s:.0}", 2.0 * m.nnz as f64 * n as f64 / best / 1e9);
        } else {
            let flops: f64 = m.col.iter().map(|&k| 2.0 * (m.ptr[k as usize + 1] - m.ptr[k as usize]) as f64).sum();
            let mut s = 0.0;
            for _ in 0..2 {
                let t = Instant::now();
                s = std::hint::black_box(spgemm(&m)).0;
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!("RES|Rust CPU spgemm|{name}|{best:.6}|{:.2}|{s:.0}", flops / best / 1e9);
        }
    }
}
