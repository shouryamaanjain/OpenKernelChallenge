# H200 probe for the wide-multicast pg2 GEMM tilings: out = src (a release layer file) + the pg2 module for the given
# configs, run at the end of prepare() against the layer's own pinned GEMM path (_gemm) on the real weights, judge-style
# (graph replays, 64 MB flush, interleaved, median). Prints 'PG' lines.
# usage: python make_pgprobe.py src.py out.py "[('pr', 256, 40, 8, 4640), ('unp', 256, 64, 4, 8192), ...]"
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "g270"))
import pg2  # noqa: E402

SRC, OUT = sys.argv[1:3]
TABLE = eval(sys.argv[3])
ODT = {"qkv": "bf16", "o": "bf16", "unp": "bf16", "pr": "f32"}
cfgs = []
rows = []
for gemm, T, NW, MC, Np in TABLE:
    c = (T, NW, min(pg2.stages(T, NW, 0), 8), MC, 0, 1, ODT[gemm])
    cfgs.append(c)
    rows.append((gemm, T, NW, MC, Np, pg2.cfg_name(c)))
cfgs = sorted(set(cfgs))
src, cpp, fns = pg2.make_src(cfgs)
src = src.replace("  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(tiles * S);",
                  "  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); if (MC > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); attr = true; }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(tiles * S);")
src = "\n".join(l for l in src.split("\n") if not re.match(r"\s*//", l))
assert "pg_set_carve" in fns

s = open(SRC).read()
block = r'''

PGP_SRC = r"""__SRC__"""
PGP_CPP = """__CPP__"""
PGP_FNS = __FNS__
PGP_ROWS = __ROWS__   # (gemm, T, NW, MC, Npad, fn)


def pgp_main(st, dev, log=print, reps=15):
    import statistics
    m = load_inline("muse_pgprobe_h200", cpp_sources=PGP_CPP, cuda_sources=PGP_SRC, functions=PGP_FNS,
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    ws = torch.zeros(16 << 20, dtype=torch.uint8, device=dev)
    cnt = torch.zeros(4096, dtype=torch.int32, device=dev)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    odt = {"qkv": torch.bfloat16, "o": torch.bfloat16, "unp": torch.bfloat16, "pr": torch.float32}
    kdim = {"qkv": 8192, "o": 1024, "unp": 4096, "pr": 8192}
    pairs = sorted({(g, T) for g, T, *_ in PGP_ROWS}, key=lambda p: (p[1], p[0]))
    g_ = torch.Generator(device=dev).manual_seed(3)
    for gemm, T in pairs:
        w = st[_LT_W[gemm]]
        N, K = int(w.shape[0]), int(w.shape[1])
        x = torch.randn((T, K), generator=g_, device=dev).to(torch.bfloat16)
        ref = torch.mm(x.float(), w.float().t())
        cands = []
        o = torch.empty((T, N), dtype=odt[gemm], device=dev)
        cands.append(("pin", (lambda o=o: _gemm(st, gemm, x, o)), o))
        for g2, T2, NW, MC, Np, fn in PGP_ROWS:
            if (g2, T2) != (gemm, T):
                continue
            wp = w if Np == N else torch.cat([w, torch.zeros((Np - N, K), dtype=w.dtype, device=dev)])
            o = torch.empty((T, Np), dtype=odt[gemm], device=dev)
            f = getattr(m, fn)
            r = f(x, wp, o, ws, cnt, 1, 0); torch.cuda.synchronize()
            if r != 0:
                log(f"PG {gemm} T={T} NW{NW} MC{MC} Np{Np}: launch status {r}"); continue
            cands.append((f"NW{NW} MC{MC} tiles{Np // NW}", (lambda f=f, wp=wp, o=o: f(x, wp, o, ws, cnt, 1, 0)), o))
        graphs = []
        for lab, f, o in cands:
            o.zero_(); f(); torch.cuda.synchronize()
            err = ((o[:, :N].float() - ref).norm() / ref.norm()).item()
            if not err < 1e-2:
                log(f"PG {gemm} T={T} {lab}: BAD err {err:.2e}"); continue
            s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                f(); f()
            torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                f()
            graphs.append((lab, gr))
        ts = {lab: [] for lab, _ in graphs}
        for r in range(reps):
            for lab, gr in (graphs if r % 2 == 0 else list(reversed(graphs))):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record(); ts[lab].append((a, b))
        torch.cuda.synchronize()
        med = {lab: statistics.median(a.elapsed_time(b) for a, b in v) * 1e3 for lab, v in ts.items()}
        pin = med.get("pin", float("nan"))
        log(f"PG {gemm} T={T} N={N} K={K}: " + " | ".join(f"{lab} {v:.1f} us ({pin / v:.3f}x)" for lab, v in sorted(med.items(), key=lambda kv: kv[1])))
    del ws, flush
'''
block = block.replace("__SRC__", src).replace("__CPP__", cpp).replace("__FNS__", repr(fns)).replace("__ROWS__", repr(rows))
anchor = "\n\ndef _lt_tune(st, dev):"
assert s.count(anchor) == 1
s = s.replace(anchor, block + anchor)
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
s = s.replace(old, "    _lt_tune(st, dev)\n    try:\n        pgp_main(st, dev, log=lambda m: print(m, flush=True))\n"
                   "    except Exception as _e:\n        print('PG failed:', repr(_e), flush=True)\n    return st\n")
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "cfgs", [pg2.cfg_name(c) for c in cfgs])
