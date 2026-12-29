"""usage: python plot.py  (from the repository root). Reads results/res_*.txt and writes figures/*.png."""
import glob, collections, statistics
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

NS = (2048, 4096, 6144, 8192); DS = ("0.1", "0.3", "1", "3", "10")
STYLE = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"), ("#f2a600", "D")]  # fixed order, shape as well as color
GPU = [("best hand-written", ("Mojo GPU basic", "Mojo GPU blocked", "CUDA C basic", "CUDA C blocked", "cubecl basic",
                              "cubecl blocked", "Rust-CUDA basic", "Rust-CUDA blocked")),
       ("cuSPARSE (CuPy)", ("cupy spmm",)), ("JAX default", ("jax-gpu spmm",)), ("JAX + cuSPARSE", ("jax-gpu-cusparse spmm",))]
CPU = [("Rust", ("Rust CPU spmm",)), ("Mojo", ("Mojo CPU spmm",)), ("SciPy", ("scipy spmm",)), ("JAX", ("jax-cpu spmm",))]
GEMM = [("Rust", ("Rust CPU spgemm",)), ("Mojo", ("Mojo CPU spgemm",)), ("SciPy", ("scipy spgemm",)), ("cuSPARSE (GPU)", ("cupy spgemm",))]

def load():
    """{(implementation, n, density): (seconds, GFLOP/s)}, without results whose checksum disagrees with the others."""
    rows = [l.strip().split("|") for f in glob.glob("results/res_*.txt") for l in open(f) if l.startswith("RES|")]
    rows = [(p[1], p[2][:-4], p) for p in rows if p[3] != "FAIL"]
    sums = collections.defaultdict(list)
    for name, case, p in rows: sums[("spgemm" in name, case)].append(float(p[5]))
    out = {}
    for name, case, p in rows:
        mid = statistics.median(sums[("spgemm" in name, case)])
        if abs(float(p[5]) - mid) > max(1.0, 2e-5 * abs(mid)): print("dropped, wrong checksum:", name, case); continue  # some programs print whole numbers
        n, d = case.split("_"); out[name, int(n), d] = (float(p[3]), float(p[4]))
    return out

def figure(R, series, title, ylabel, metric, along, file, log_y=False):
    panels, xs = (DS, NS) if along == "n" else (NS, DS)
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels) + 1, 3.6), sharey=True)
    for ax, panel in zip(axes, panels):
        for (label, names), (color, marker) in zip(series, STYLE):
            pts = []
            for x in xs:
                n, d = (x, panel) if along == "n" else (panel, x)
                v = [R[m, n, d][metric] for m in names if (m, n, d) in R]
                if v: pts.append((float(x), max(v) if metric else min(v)))
                else: pts.append((float(x), float("nan")))  # leaves a gap for out-of-memory or wrong results
            ax.plot(*zip(*pts), color=color, marker=marker, markersize=6, linewidth=2, label=label)
        ax.set_title(f"{panel}% nonzeros" if along == "n" else f"n = {panel}", fontsize=10, color="#191919")
        if along == "n": ax.set_xticks(NS, [f"{n // 1024}k" for n in NS]); ax.set_xlabel("n", color="#666666")
        else: ax.set_xscale("log"); ax.set_xticks([float(d) for d in DS], DS); ax.minorticks_off(); ax.set_xlabel("nonzeros, %", color="#666666")
        if log_y: ax.set_yscale("log")
        ax.grid(color="#e6e6e6", linewidth=1); ax.tick_params(colors="#666666", labelsize=8)
        for s in ax.spines.values(): s.set_visible(False)
    if not log_y: axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel(ylabel, color="#666666")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color="#191919")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"figures/{file}.png", dpi=130, facecolor="white"); plt.close(fig)

if __name__ == "__main__":
    import os; os.makedirs("figures", exist_ok=True); R = load()
    for along in ("n", "density"):
        figure(R, GPU, f"SpMM on the GPU vs {along}", "GFLOP/s (higher is better)", 1, along, f"spmm_gpu_vs_{along}")
        figure(R, CPU, f"SpMM on one CPU core vs {along}", "GFLOP/s (higher is better)", 1, along, f"spmm_cpu_vs_{along}")
        figure(R, GEMM, f"SpGEMM time vs {along}", "seconds, log scale (lower is better)", 0, along, f"spgemm_vs_{along}", log_y=True)
