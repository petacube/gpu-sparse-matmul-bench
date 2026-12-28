pub struct Csr { pub n: usize, pub nnz: usize, pub ptr: Vec<u32>, pub col: Vec<u32>, pub val: Vec<f32> }
pub fn load(path: &str) -> Csr {
    let b = std::fs::read(path).unwrap();
    let w: Vec<[u8; 4]> = b.chunks_exact(4).map(|c| c.try_into().unwrap()).collect();
    let n = u32::from_le_bytes(w[0]) as usize;
    let nnz = u32::from_le_bytes(w[1]) as usize;
    let u = |r: &[[u8; 4]]| r.iter().map(|&x| u32::from_le_bytes(x)).collect::<Vec<u32>>();
    Csr { n, nnz, ptr: u(&w[2..n + 3]), col: u(&w[n + 3..n + 3 + nnz]), val: w[n + 3 + nnz..].iter().map(|&x| f32::from_le_bytes(x)).collect() }
}
pub fn dense(n: usize) -> Vec<f32> {
    (0..n * n).map(|x| ((x / n * 5 + x % n * 11) % 10) as f32 / 10.0).collect()
}
