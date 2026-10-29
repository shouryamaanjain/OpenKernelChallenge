# oel (src/oel.cu) vs og (src/og.cu) for o m <= 128: exactness + judge-style timing (graph replays, 256 MB flush before
# each, alternating order, minus a trivial graph). usage (container): python scratch/oel/oeltest.py [m ...]
import os, sys, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
R = '/work/muse_bf16_proj/'
strip = lambda s: s.replace('#include <torch/extension.h>\n', '').replace('#include <ATen/cuda/CUDAContext.h>\n', '')
PRE = '#include <c10/cuda/CUDAStream.h>\nnamespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }\n'
OEL_LIST = os.environ.get("OEL_LIST", "OELL(6, 0) OELL(6, 2) OELL(6, 4) OELL(5, 4) OELL(4, 4)")
src = PRE + '#define OEL_LIST ' + OEL_LIST + '\n' + strip(open(R + 'src/oel.cu').read()) + '\n' + strip(open(R + 'src/og.cu').read())
cpp = ("void oel_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t STG, int64_t abl, torch::Tensor dbg, torch::Tensor ws, torch::Tensor flag, torch::Tensor tick);\n"
       "void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL);\n")
ext = load_inline("oeltest_" + str(abs(hash(src)) % 10**8), cpp_sources=cpp, cuda_sources=src, functions=["oel_run", "og_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
dev = "cuda"
W = ref.generate_weights(ref.WEIGHTS_SEED)["o"].contiguous()


def pack_w_og(w):
    N, K = w.shape
    KB = K // 64
    t = w.contiguous().view(N // 64, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    srcc = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
    return torch.gather(t, 3, srcc.view(1, 1, 64, 8, 1).expand(N // 64, KB, 64, 8, 8)).contiguous()


wpk = pack_w_og(W)
nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
WS = torch.zeros(128 * 8192, dtype=torch.float32, device=dev)
FLAG = {k: torch.zeros(128, dtype=torch.int32, device=dev) for k in range(8)}
TICK = {k: torch.zeros(128, dtype=torch.int32, device=dev) for k in range(8)}
OE = lambda wpk, x, o, stg, ab, d, k=0: ext.oel_run(wpk, x, o, stg, ab, d, WS, FLAG[k], TICK[k])
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
ms = [int(a) for a in sys.argv[1:]] or [128, 100, 33]


def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize(); return g


def tg(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


z = torch.zeros(1, device=dev)
gfix = graph(lambda: z.add_(1))
for m in ms:
    for dist in ("normal", "outliers"):
        data = ref.generate_input(m, "o", seed=100 + m, dist=dist)
        x = data["x"]
        rf = (x.double() @ W.double().t())
        for nm, fn in (("oel6 cluster", lambda o: OE(wpk, x, o, 6, 0, nodbg)), ("oel6 GX", lambda o: OE(wpk, x, o, 6, 4, nodbg, 4)),
                       ("og", lambda o: ext.og_run(wpk, x, o, 128, 1, 1, 8, 1, nodbg, 0, 1, 1))):
            for rep in range(3):
                o = torch.full((m, 8192), float("nan"), dtype=torch.bfloat16, device=dev)
                fn(o); torch.cuda.synchronize()
                ok, msg = ref.check_implementation(data, o, {"o": W})
                exact = bool((o == rf.to(torch.bfloat16)).all()) if rep == 0 else None
                if not ok or rep == 0:
                    print(f"m={m} {dist} {nm} rep{rep}: {'PASS' if ok else 'FAIL'} bitwise-vs-bf16(ref) {exact} {msg[:90]}", flush=True)
    x = ref.generate_input(m, "o", seed=7)["x"]
    o1 = torch.empty((m, 8192), dtype=torch.bfloat16, device=dev); o2 = torch.empty_like(o1)
    ext.og_run(wpk, x, o1, 128, 1, 1, 8, 1, nodbg, 0, 1, 1)
    o3 = torch.empty_like(o1); OE(wpk, x, o3, 6, 0, nodbg)   # cluster variant: same summation order
    gq = graph(lambda: OE(wpk, x, o2, 6, 4, nodbg, 5))
    bad = 0
    for r_ in range(30):
        o2.fill_(float("nan")); FL.sum(); gq.replay(); torch.cuda.synchronize()
        bad += int(not bool((o2.float() - o3.float()).abs().max() <= 0.0))
    print(f"m={m} GX graph replays: {bad} / 30 differ from the cluster variant (bitwise)", flush=True)
    outs = [torch.empty((m, 8192), dtype=torch.bfloat16, device=dev) for _ in range(6)]
    cands = [("oel STG6 cluster", lambda o=outs[0]: OE(wpk, x, o, 6, 0, nodbg)), ("oel STG6 GX", lambda o=outs[1]: OE(wpk, x, o, 6, 4, nodbg, 1)),
             ("oel STG6 plain no-exch(diag)", lambda o=outs[2]: OE(wpk, x, o, 6, 2, nodbg)), ("oel STG5 GX", lambda o=outs[3]: OE(wpk, x, o, 5, 4, nodbg, 2)),
             ("og 128,1,1,8,WP1", lambda o=outs[4]: ext.og_run(wpk, x, o, 128, 1, 1, 8, 1, nodbg, 0, 1, 1))]
    gs = [graph(f) for _, f in cands] + [gfix]
    tg(gs, 5)
    res = [tg(gs, 31) for _ in range(5)]
    for i, (nm, _) in enumerate(cands):
        v = sorted(r[i] - r[-1] for r in res)
        print(f"m={m} t {v[2]:6.2f} [{v[0]:.2f}..{v[-1]:.2f}] {nm}", flush=True)
    # timeline of oel STG6: start, early done, late done, partner added, end (median over CTAs, median of 7 replays)
    dbg = torch.zeros(128 * 8, dtype=torch.int64, device=dev)
    o = outs[5]
    g = graph(lambda: OE(wpk, x, o, 6, 4, dbg, 3))
    vals = []
    for _ in range(7):
        dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
        d = dbg.view(128, 8).double(); t0 = d[:, 0].min()
        vals.append(torch.where(d > 0, (d - t0) / 1e3, torch.full_like(d, float("nan"))))
    v = torch.stack(vals).nanmedian(dim=0).values
    q = lambda k: f"{float(v[:, k].nanmedian()):.2f}/{float(v[:, k].max()):.2f}"
    print(f"m={m} TL oel STG6 GX (median/max us): early {q(1)} | late {q(2)} | +partner {q(3)} | end {q(4)}", flush=True)
