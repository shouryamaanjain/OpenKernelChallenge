"""v90 = v89 + pinned cuBLASLt configs (muse_bf16_proj's lts.cu, + FP32 output) for the T = 128 / 256 GEMMs; prepare()
times a few candidates per shape (from dev/lts/search.py on the H100) against cuBLAS's default and keeps the fastest."""
import sys
src = open(sys.argv[1]).read()
lts = open("/home/ubuntu/okc-work/muse_decode_layer/dev/lts/lts.cu").read()
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (old[:100], src.count(old))
    src = src.replace(old, new)
# 1. lts code at the end of the main module's CUDA source
i = src.index('\nCUDA_SRC = r"""')
j = src.index('"""', i + len('\nCUDA_SRC = r"""'))
src = src[:j] + "\n" + lts + "\n" + src[j:]
rep("""void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);""",
    """void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);""")
rep("""                           functions=["wgemmc", "wgemm", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)""",
    """                           functions=["wgemmc", "wgemm", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc", "lts_run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcublasLt"], verbose=False)""")
# 2. tuning in prepare()
rep("""    _build_join(ths, errs)
    torch.cuda.synchronize()
    return st
""", """    _build_join(ths, errs)
    torch.cuda.synchronize()
    _lt_tune(st, dev)
    return st


# pinned cuBLASLt configs (layout, 9 algo-config values) per (GEMM, T): the H100 search's best few (dev/lts/search.py)
_LT_CANDS = {
    ("qkv", 128): [(1, (66, 15, 1, 0, 0, 0, 35, 0, 2)), (3, (66, 15, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 15, 1, 0, 0, 1, 35, 0, 2)), (1, (66, 15, 1, 0, 0, 0, 35, 0, 4))],
    ("qkv", 256): [(0, (66, 124, 1, 0, 0, 0, 35, 0, 3)), (2, (66, 124, 1, 0, 0, 0, 35, 0, 3)), (0, (66, 124, 1, 0, 0, 0, 35, 0, 2)), (0, (66, 134, 1, 0, 0, 0, 35, 0, 9))],
    ("o", 128): [(2, (66, 15, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 17, 1, 0, 0, 0, 35, 0, 3)), (0, (66, 28, 1, 0, 0, 0, 35, 0, 4))],
    ("o", 256): [(3, (66, 17, 1, 0, 0, 0, 35, 0, 5)), (3, (66, 18, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 17, 1, 0, 0, 0, 35, 0, 2))],
    ("unp", 128): [(1, (66, 18, 1, 0, 0, 4, 35, 0, 5)), (3, (66, 17, 1, 0, 0, 5, 35, 0, 2)), (1, (66, 18, 1, 0, 0, 4, 35, 0, 3))],
    ("unp", 256): [(3, (66, 20, 1, 0, 0, 4, 35, 0, 5)), (1, (66, 20, 1, 0, 0, 0, 35, 0, 3)), (3, (66, 20, 1, 0, 0, 4, 35, 0, 2))],
    ("pr", 128): [(3, (66, 105, 1, 0, 0, 0, 35, 0, 4)), (3, (66, 18, 1, 0, 0, 0, 35, 0, 6)), (1, (66, 17, 1, 0, 0, 7, 35, 0, 4))],
    ("pr", 256): [(2, (66, 183, 1, 0, 0, 0, 35, 0, 3)), (0, (66, 183, 1, 0, 0, 4, 35, 0, 3)), (0, (66, 125, 1, 0, 0, 4, 35, 0, 5))],
}
_LT_W = {"qkv": "qkv", "o": "o", "unp": "unpooler", "pr": "pr"}
_LT_ODT = {"qkv": torch.bfloat16, "o": torch.float32, "unp": torch.float32, "pr": torch.float32}
_LT_ON = int(os.environ.get("MUSE_LT", "1"))


def _gemm(st, name, x, out):
    \"\"\"out[T, N] = x @ W^T: the pinned cuBLASLt config chosen in prepare() for this (GEMM, T), else cuBLAS.\"\"\"
    ch = st["lt"].get((name, x.shape[0]))
    w = st[_LT_W[name]]
    if ch is None:
        if out.dtype == torch.float32:
            torch.mm(x, w.t(), out_dtype=torch.float32, out=out)
        else:
            torch.mm(x, w.t(), out=out)
        return out
    layout, cfg = ch
    _load().lts_run(x, st[_LT_W[name] + "_T"] if layout & 1 else w, out, cfg, st["lt_ws"], layout)
    return out


def _lt_tune(st, dev):
    \"\"\"Time each candidate config (cold-L2 graph replays, alternating) against cuBLAS; keep the fastest per shape.\"\"\"
    st["lt"] = {}
    if not _LT_ON:
        return
    ext = _load()
    st["lt_ws"] = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
    for nm in ("qkv", "o", "unp", "pr"):
        st[_LT_W[nm] + "_T"] = st[_LT_W[nm]].t().contiguous()
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    import statistics
    for (nm, T), cands in _LT_CANDS.items():
        w = st[_LT_W[nm]]
        N, K = w.shape
        x = torch.randn((T, K), device=dev).to(torch.bfloat16)
        outs, graphs, chs = [], [], []
        for ch in [None] + [(L, torch.tensor(list(c) + [0], dtype=torch.int64)) for L, c in cands]:
            o = torch.empty((T, N), dtype=_LT_ODT[nm], device=dev)
            if ch is not None:
                try:
                    if ext.lts_run(x, st[_LT_W[nm] + "_T"] if ch[0] & 1 else w, o, ch[1], st["lt_ws"], ch[0]) != 0:
                        continue
                    torch.cuda.synchronize()
                except Exception:
                    continue
            st["lt"][(nm, T)] = ch
            g = torch.cuda.CUDAGraph()
            _gemm(st, nm, x, o); torch.cuda.synchronize()
            with torch.cuda.graph(g):
                _gemm(st, nm, x, o)
            outs.append(o); graphs.append(g); chs.append(ch)
        ts = [[] for _ in graphs]
        for r in range(12):
            for i in (range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))):
                flush.zero_()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); graphs[i].replay(); b.record(); ts[i].append((a, b))
        torch.cuda.synchronize()
        med = [statistics.median(a.elapsed_time(b) for a, b in t) for t in ts]
        best = min(range(len(med)), key=lambda i: med[i])
        st["lt"][(nm, T)] = chs[best]
        print(f"lt {nm} T={T}: cuBLAS {med[0] * 1e3:.1f} us, chosen {'cuBLAS' if chs[best] is None else chs[best][0]} {med[best] * 1e3:.1f} us", flush=True)
        del graphs
""")
# 3. kernel_fn: T > 32 GEMMs through _gemm
rep("""        qkv_bf = torch.mm(data["attn_input"], st["qkv"].t())""",
    """        qkv_bf = _gemm(st, "qkv", data["attn_input"], torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16))""")
rep("""        a = torch.mm(og, st["o"].t(), out_dtype=torch.float32)""",
    """        a = _gemm(st, "o", og, torch.empty((T, HIDDEN), device=dev, dtype=torch.float32))""")
rep("""        pr = torch.mm(h, st["pr"].t(), out_dtype=torch.float32)          # [T, 4096 + 256 hi + 256 lo]""",
    """        pr = _gemm(st, "pr", h, torch.empty((T, D_EXPERT + 2 * N_EXPERTS), device=dev, dtype=torch.float32))  # [T, 4096 + 256 hi + 256 lo]""")
rep("""        f = torch.mm(moe, st["unpooler"].t(), out_dtype=torch.float32)""",
    """        f = _gemm(st, "unp", moe, torch.empty((T, HIDDEN), device=dev, dtype=torch.float32))""")
src = src.replace("muse_layer_v89", "muse_layer_v90")
open(sys.argv[2], "w").write(src)
print("ok")
