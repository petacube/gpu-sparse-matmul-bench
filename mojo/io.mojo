from std.memory import alloc

comptime FP = UnsafePointer[Float32, MutUntrackedOrigin]
comptime UP = UnsafePointer[UInt32, MutUntrackedOrigin]


struct Csr(Movable):
    var n: Int
    var nnz: Int
    var ptr: UP
    var col: UP
    var val: FP

    def __init__(out self, path: String) raises:
        var bytes: List[UInt8]
        with open(path, "r") as f:
            bytes = f.read_bytes()
        var w = bytes.unsafe_ptr().bitcast[UInt32]()
        self.n = Int(w[0])
        self.nnz = Int(w[1])
        self.ptr = alloc[UInt32](self.n + 1)
        self.col = alloc[UInt32](self.nnz)
        self.val = alloc[Float32](self.nnz)
        var fv = bytes.unsafe_ptr().bitcast[Float32]()
        for i in range(self.n + 1):
            self.ptr[i] = w[2 + i]
        for p in range(self.nnz):
            self.col[p] = w[self.n + 3 + p]
            self.val[p] = fv[self.n + 3 + self.nnz + p]
