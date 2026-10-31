# wqx (src/wqx_body.cu) correctness + judge-style timing on the local GPU (agent_m128b; adapted from agent_m128/wqgtest.py)
# usage (in the container): python scratch/agent_m128b/wqxtest.py layer:m:WS:XS:S[:ABL[:SKEW]] ...
#   ABL: see src/wqx_body.cu (0 / 128 / 512 exact; others diagnostics, timed only)
#   env WQG="layer:m:WS:XS:CL:S:ABL[:SKEW];..." also times wqg configs (src/wqg_body.cu) for comparison
#   env TL=1 prints per-CTA timelines (globaltimer) of every spec; env REPS (default 41), ROUNDS (default 5)
#   env NOCUBLAS=1 skips the cuBLAS lines
# Exactness: (1) one-hot probe rows aimed at the escape columns (smallest |w|) must equal the bf16-rounded FP64
# reference bit for bit (max |diff| == 0), (2) judge-like inputs (reference.generate_input, normal + outliers): rel L2
# vs FP64 and the judge's per-row check, each replayed 3x.
# Timing: CUDA graph of one launch, cold L2 (a 256 MB read before every replay), alternating order, median over REPS,
# median over ROUNDS, minus a trivial-kernel graph (t = judge-like time without the graph launch overhead).
import os, sys, statistics, torch, importlib.util, fcntl, time
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m128')
import wqg_host as wh
sys.path.insert(0, "/work/muse_bf16_proj/scratch/agent_m128b")
import wqx_host as xh
sys.path.insert(0, "/work/muse_bf16_proj/scratch/wqxp")
import wqk2_host as kh
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ROOT = '/work/muse_bf16_proj'
BODY = os.environ.get("WQXBODY", ROOT + '/src/wqkn.cu')
specs = []
for s in sys.argv[1:]:
    p = s.split(':')
    layer, m, WS, XS, S = p[0], *map(int, p[1:5])
    ABL = int(p[5]) if len(p) > 5 else 0
    SK = int(p[6]) if len(p) > 6 else 0
    specs.append((layer, m, WS, XS, S, ABL, SK))
EXACT = (0, 2048, 65536, 131072, 262144, 393216, 917504, 2490368, 3014656, 4587520, 6684672, 8781824, 17170432, 25559040, 33947648, 134610944, 403046400, 134348800, 402784256, 671481856, 671219712, 1208352768)
EXACT4 = (134610944, 134611200, 134615040)
# diagnostic (inexact / timing-only) bits; every ABL without them gets the exactness checks
DIAGBITS = 1 | 2 | 4 | 8 | 16 | 64 | 256 | 8192 | 1048576 | 67108864
NTOF = lambda m: 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128
lst = sorted({f"X({WS}, {XS}, {S}, {ABL}, {NTOF(m)})" for (_, m, WS, XS, S, ABL, SK) in specs})
pre = "#define WQKN_LIST(X) " + " ".join(lst) + "\n"
src = open(BODY).read()
name = "wqx_" + str(abs(hash(pre + src + os.environ.get("WQXFLAGS", ""))) % 10**10)
t0 = time.time()
ext = load_inline(name, cpp_sources="void wqkn_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t XS, int64_t WS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs);",
                  cuda_sources=pre + src, functions=["wqkn_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-Xptxas=-v"] + os.environ.get("WQXFLAGS", "").split(),
                  extra_ldflags=["-lcuda"], verbose=os.environ.get("VERB") == "1")
print(f"compiled in {time.time() - t0:.0f}s", flush=True)
wqgspecs = [s for s in os.environ.get("WQG", "").split(';') if s]
wqgext = None
if wqgspecs:
    gl = set()
    for s in wqgspecs:
        p = list(map(int, s.split(':')[1:]))
        gl.add(f"X(2, {p[1]}, {p[2]}, {p[3]}, {p[4]}, {p[5]})")
    gpre = "#define WQG_LIST(X) " + " ".join(sorted(gl)) + "\n"
    wqgext = load_inline("wqgcmp_" + str(abs(hash(gpre + open(ROOT + '/src/wqg_body.cu').read())) % 10**8),
                         cpp_sources="void wqg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor stg, torch::Tensor sync, int64_t KB, int64_t base, int64_t KQ, int64_t WS, int64_t XS, int64_t CL, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs);",
                         cuda_sources=gpre + open(ROOT + '/src/wqg_body.cu').read(), functions=["wqg_run"],
                         extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"], extra_ldflags=["-lcuda"], verbose=False)
_lk = open('/work/.gpu.lock', 'w')
if not os.environ.get('NOLOCK'):
    fcntl.flock(_lk, fcntl.LOCK_EX)   # held for all GPU work (timelines + timing); released at exit
print('gpu lock acquired', time.strftime('%H:%M:%S'), flush=True)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')   # 256 MB: cold L2 before every replay
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
cache = {}
def even_starts(KB, S, sk=0):
    """K rank boundaries with an even k-block count per rank (pairs of k-blocks spread evenly, extras to the first ranks);
    sk: k-blocks moved (in pairs, round robin) from the writer ranks 2.. to each of ranks 0 and 1 (R0 readers)"""
    pairs = KB // 2
    cnt = [2 * (pairs // S + (1 if r < pairs % S else 0)) for r in range(S)]
    for i in range(sk):
        o = i % 2
        w = max(range(2, S), key=lambda r: (cnt[r], -r))
        cnt[o] += 2; cnt[w] -= 2
    st = [0]
    for c in cnt: st.append(st[-1] + c)
    assert st[-1] == KB
    return st
def comp(layer):
    if layer not in cache: cache[layer] = sub.compress_nat(W[layer].contiguous())
    return cache[layer]
def probe_x(layer, m):
    """candcheck rows: one-hot at the columns of the smallest |w| (escapes) and random columns, powers of two."""
    w = W[layer]; K = w.shape[1]
    a = w.float().abs()
    cols = (torch.argsort(a.flatten())[:4 * m] % K).tolist()
    g = torch.Generator(device='cuda').manual_seed(7)
    x = torch.zeros((m, K), device='cuda')
    for i in range(m):
        cidx = cols[i] if i % 2 == 0 else int(torch.randint(K, (1,), generator=g, device='cuda'))
        x[i, cidx] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    return x.to(torch.bfloat16)
def tlcols(dd, k):
    v = dd[:, k]; v = v[(v > 0) & (v < 1e3)] if k else v
    return "-" if v.numel() == 0 else f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"
def timeline(run, G, x, o, DW=16):
    dbg = torch.zeros(G * DW, dtype=torch.int64, device='cuda')
    runs = []
    for r in range(7):
        dbg.zero_(); FL.sum(); torch.cuda.synchronize()
        run(x, o, dbg); torch.cuda.synchronize()
        raw = dbg.view(G, DW).cpu().double()
        d = raw.clone(); t0_ = d[:, 0].min()
        d = torch.where(raw > 0, (d - t0_) / 1e3, torch.full_like(d, float('nan')))
        d[:, 5] = raw[:, 5]; d[:, 8:16] = raw[:, 8:16]
        if DW == 160: d[:, 16:80] = raw[:, 16:80]
        runs.append(d)
    return torch.stack(runs).nanmedian(dim=0).values
def arrivals(dd, base, n):
    """median over CTAs of the chunk arrival times (us) at a few chunk indices + the median per-chunk slope"""
    a = dd[:, base:base + n]
    med = a.nanmedian(dim=0).values
    idx = [c for c in (0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 15, 20, 24, 28, 31) if c < n]
    sl = float(((med[n - 1] - med[min(4, n - 1)]) / max(1, n - 1 - min(4, n - 1))))
    return " ".join(f"c{c}:{float(med[c]):.2f}" for c in idx) + f" | slope {sl * 1e3:.0f} ns/chunk"
keep, gs, names, tls = [], [], [], []
for (layer, m, WS, XS, S, ABL, SK) in specs:
    w = W[layer]; n, K = w.shape
    cn = comp(layer); KB = cn["KB"]; RT = n // 64
    starts = wh.wqg_starts(KB, S, 2, SK) if S <= 2 else even_starts(KB, S, SK)
    GWx = 2
    key = ("x", layer, tuple(starts), GWx, bool(ABL & 128))
    if key not in cache:
        un = sub.wg_units(cn["units"], 1)
        cache[key] = (wh.wqg_stream(un, starts, GWx), kh.plan_wqkl(cn["S"], KB, starts, cn["rows"], cn["cols"], cn["hb"], ev=not (ABL & 128)).cuda(),
                      torch.tensor(starts, dtype=torch.int64))
    ust, esc, kbs = cache[key]
    G = RT * S
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    stg = torch.zeros(RT * 2 * 2 * (S // 2 - 1) * 8192 if S >= 4 else 1, dtype=torch.float32, device='cuda')
    sync = torch.zeros(G if S >= 4 else 1, dtype=torch.int32, device='cuda')
    keep += [stg, sync]
    run = (lambda x, o, dbg=nodbg, ust=ust, esc=esc, KB=KB, base=cn["base"], WS=WS, XS=XS, S=S, ABL=ABL, kbs=kbs, stg=stg, sync=sync:
           ext.wqkn_run(ust, x, o, esc, KB, base, WS, XS, S, dbg, ABL, kbs))
    tag = f"wqkn {layer} m={m} (XS{WS},WS{XS},S{S}) abl={ABL} sk={SK}"
    msg = ""
    if ABL in EXACT or (ABL & DIAGBITS) == 0:
        xp = probe_x(layer, m)
        rp = (xp.double() @ w.double().t()).to(torch.bfloat16)
        worst = 0.0
        for rep in range(3):
            o.fill_(float('nan')); run(xp, o); torch.cuda.synchronize()
            worst = max(worst, float((o.double() - rp.double()).abs().nan_to_num(1e30).max()))
        errs = []
        for dist in ("normal", "outliers"):
            d = ref.generate_input(m, layer, seed=11 if dist == "normal" else 13, dist=dist)
            for rep in range(3):
                o.fill_(float('nan')); run(d["x"], o); torch.cuda.synchronize()
                ok, cm = ref.check_implementation(d, o, W)
                r64 = d["x"].double() @ w.double().t()
                errs.append(float((o.double() - r64).norm() / r64.norm()))
                if not ok: msg += f" CHECK-FAIL({dist}: {cm[:80]})"
        msg += f" probe|diff|max={worst:.1e} relL2={max(errs):.2e}" + ("" if worst == 0 else " PROBE-MISMATCH")
    x = ref.generate_input(m, layer, seed=3)["x"]
    run(x, o); torch.cuda.synchronize()
    keep += [ust, esc, o, x]
    if os.environ.get("TL"):
        DW = 160 if ABL & (1048576 | 512) else 16
        dd = timeline(run, G, x, o, DW)
        nsm = len(set(int(s) for s in dd[:, 5].tolist()))
        if os.environ.get("DUMPTL"):
            torch.save({"tag": tag, "dd": dd}, os.environ["DUMPTL"] + f".{len(tls)}.pt")
        lcyc = dd[:, 15]
        tls.append(f"TL {tag}: SMs {nsm} | first {tlcols(dd, 1)} | loopend {tlcols(dd, 2)} wg1 {tlcols(dd, 7)} | sent {tlcols(dd, 3)} | recvd {tlcols(dd, 4)} | end {tlcols(dd, 6)}"
                   f" | loop kclk med {float(lcyc.median()) / 1e3:.1f} p90 {float(lcyc.quantile(0.9)) / 1e3:.1f} max {float(lcyc.max()) / 1e3:.1f}")
        if ABL & 512:
            for h_ in range(2):
                st_ = dd[:, 16 + 32 * h_: 16 + 32 * h_ + 30].reshape(-1, 5, 6).median(dim=0).values  # steps 4..8
                tls.append(f"KT {tag} WG{h_} (clk from loop start, median CTA; start/issued/retired/decoded/patched/end):")
                for v_ in range(5):
                    tls.append("    v%d: " % (v_ + 8) + " ".join(f"{float(x):7.0f}" for x in st_[v_]))
        if ABL & 1048576:
            nch = (KB // S) // (2 if ABL & 262144 else 1)
            tls.append(f"ARR-W {tag}: " + arrivals(dd, 16, nch))
            tls.append(f"ARR-x {tag}: " + arrivals(dd, 80, nch))
        if "WQX_ECLK" in os.environ.get("WQXFLAGS", ""):
            nm_ = ["clwait", "sends", "recvwait", "adds", "bf16tile", "store"] if S != 4 else ["clwait", "LLstores", "dsmem", "LLloads", "recv+adds", "tile+store"]
            med = [float(dd[:, 8 + i].median()) for i in range(6)]
            tls.append(f"ECLK {tag}: epilogue clk (thread 0, median CTA): " + " | ".join(f"{a} {v:.0f}" for a, v in zip(nm_, med)) + f" | total {float(dd[:, 14].median()):.0f} (max CTA {float(dd[:, 14].max()):.0f})")
        if "WQX_CLK" in os.environ.get("WQXFLAGS", ""):
            nk = (KB // S)
            ck = [float(dd[:, 8 + i].median()) / nk for i in range(7)]
            tls.append(f"CLK {tag}: clk/k-block (warp 0, median CTA) xwait {ck[0]:.0f} | issue {ck[1]:.0f} | wait1 {ck[2]:.0f} | decode {ck[3]:.0f} | patch {ck[4]:.0f} | relw {ck[5]:.0f} | wwait+lds {ck[6]:.0f} | sum {sum(ck):.0f} | failed probes {float(dd[:, 15].median()):.0f}")
    gs.append(graph(lambda run=run, x=x, o=o: run(x, o))); names.append(tag + msg)
for s in wqgspecs:
    pp = s.split(':'); layer = pp[0]; v = list(map(int, pp[1:]))
    m, WS, XS, CL, S, ABL = v[:6]; SK = v[6] if len(v) > 6 else 0
    w = W[layer]; n, K = w.shape; cn = comp(layer); KB = cn["KB"]; RT = n // 128
    starts = wh.wqg_starts(KB, S, CL, SK)
    GW = 1 << ((ABL >> 13) & 3)
    key = ("g", layer, tuple(starts), GW, bool(ABL & 65536))
    if key not in cache:
        un = sub.wg_units(cn["units"], 2)
        cache[key] = (wh.wqg_stream(un, starts, GW), wh.plan_wqg(cn["S"], KB, starts, cn["rows"], cn["cols"], cn["hb"], KQ=1 if ABL & 65536 else 2).cuda(),
                      torch.tensor(starts, dtype=torch.int64))
    ust, esc, kbs = cache[key]
    G = RT * S; NWR = wh.nwr(S, CL)
    stg = torch.empty(max(1, RT * NWR * 8 * 2048), dtype=torch.float32, device='cuda')
    sync = torch.zeros(G + RT * 8 * 32, dtype=torch.int32, device='cuda')
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    x = ref.generate_input(m, layer, seed=3)["x"]
    f = (lambda dbg=nodbg, ust=ust, esc=esc, stg=stg, sync=sync, x=x, o=o, KB=KB, base=cn["base"], WS=WS, XS=XS, CL=CL, S=S, ABL=ABL, kbs=kbs:
         wqgext.wqg_run(ust, x, o, esc, stg, sync, KB, base, 2, WS, XS, CL, S, dbg, ABL, kbs))
    f(); torch.cuda.synchronize()
    r64 = x.double() @ w.double().t()
    err = float((o.double() - r64).norm() / r64.norm())
    keep += [ust, esc, stg, sync, x, o]
    gs.append(graph(f)); names.append(f"wqg {layer} m={m} (WS{WS},XS{XS},CL{CL},S{S}) abl={ABL} sk={SK} relL2={err:.1e}")
if not os.environ.get("NOCUBLAS"):
    for (layer, m) in sorted({(sp[0], sp[1]) for sp in specs}):
        w = W[layer]; x = ref.generate_input(m, layer, seed=3)["x"]
        ob = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda'); keep += [x, ob]
        gs.append(graph(lambda x=x, w=w, ob=ob: torch.mm(x, w.t(), out=ob))); names.append(f"cuBLAS {layer} m={m}")
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
if os.environ.get("NOTIME"):
    for line in tls: print(line, flush=True)
    for nm in names: print("  -   ", nm, flush=True)
    sys.exit(0)
REPS, ROUNDS = int(os.environ.get("REPS", 41)), int(os.environ.get("ROUNDS", 5))
tg(gs + [gfix], 3)
res = [tg(gs + [gfix], REPS) for _ in range(ROUNDS)]
for line in tls: print(line, flush=True)
for i, nm in enumerate(names):
    v = [r[i] - r[-1] for r in res]
    print(f"{statistics.median(v):7.2f} us [{min(v):6.2f}..{max(v):6.2f}]  {nm}", flush=True)
print(f"(gfix {statistics.median(r[-1] for r in res):.2f} us)")
