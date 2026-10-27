# o projection candidates: exactness (rel L2 vs fp64, probe rows bit-exact) + judge-like timing (cold L2, CUDA-graph
# replay of just the kernel, median of many reps minus a trivial-kernel graph). Run inside the okc container:
#   python scratch/agent_o/ogtest.py m:og:NT,NWG,KQ,STG,WP  m:ol:NT  m:mm  m:lt:LAYOUT,c0,..,c8  ...
# env: OGNAME (extension name), OGTL=1 (timeline stamps for og), REPS
import os, sys, statistics, torch, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
D = '/work/muse_bf16_proj/scratch/agent_o/'
cfgs = []
for a in sys.argv[1:]:
    p = a.split(':')
    cfgs.append((int(p[0]), p[1], [int(v) for v in p[2].split(',')] if len(p) > 2 and p[2] else []))
ogl = list(dict.fromkeys(f"OGL({c[0]}, {c[1]}, {c[2]}, {c[3]}, {c[4]}, {c[5] if len(c) > 5 else 0}, {c[6] if len(c) > 6 else 1}, {c[7] if len(c) > 7 else 1})" for m, k, c in cfgs if k == "og"))
body = open(D + 'og_body.cu').read().replace('// @@WGSS@@', open(D + 'wgss_all.inc').read())
src = "#define OG_LIST " + " ".join(ogl) + "\n" + body + "\n" + open(D + 'ol_ref.cu').read() + "\n" + open(D + 'lts_ref.cu').read()
CPP = ("void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL);\n"
       "void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);\n"
       "int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);")
ext = load_inline(os.environ.get("OGNAME", "ogt1"), cpp_sources=CPP, cuda_sources=src, functions=["og_run", "ol_run", "lts_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-Xptxas=-v"] if os.environ.get("PTXV") else []) + (["-DOG_TL"] if os.environ.get("OGTL") else []),
                  extra_ldflags=["-lcublasLt"], verbose=bool(os.environ.get("PTXV")))


def pack_w(w):   # [N, K] -> [N / 64][KB][64 rows][64 k], 128B-swizzled per 1 KB atom (physical chunk = chunk ^ (row % 8))
    N, K = w.shape
    KB = K // 64
    t = w.view(N // 64, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    srcc = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
    return torch.gather(t, 3, srcc.view(1, 1, 64, 8, 1).expand(N // 64, KB, 64, 8, 8)).contiguous()


W = ref.generate_weights(ref.WEIGHTS_SEED)["o"].contiguous()
WPK = pack_w(W)
WT = W.t().contiguous()
LTWS = torch.empty(32 << 20, dtype=torch.uint8, device='cuda')
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
NODBG = torch.empty(0, dtype=torch.int64, device='cuda')


def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g


def tg(gs, reps=int(os.environ.get("REPS", 41))):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep, groups, inputs = [], {}, {}
for m, kind, c in cfgs:
    if m not in inputs:
        x = ref.generate_input(m, "o", seed=11)["x"].clone()
        g = torch.Generator(device='cuda').manual_seed(5)
        for i in range(0, m, 3):     # extra probe rows: one power of two at a random column
            col = int(torch.randint(1024, (1,), generator=g, device='cuda'))
            x[i] = 0; x[i, col] = 2.0 ** int(torch.randint(-3, 7, (1,), generator=g, device='cuda'))
        refo = x.double() @ W.double().t()
        prow = ((x != 0).sum(1) == 1).nonzero().flatten()
        inputs[m] = (x, refo, prow)
    x, refo, prow = inputs[m]
    o = torch.empty((m, 8192), dtype=torch.bfloat16, device='cuda'); keep.append(o)
    if kind == "og":
        NT, NWG, KQ, STG, WP = c[:5]
        ab = c[5] if len(c) > 5 else 0
        wsrc = WPK if WP else W
        mwv = c[6] if len(c) > 6 else 1
        clv = c[7] if len(c) > 7 else 1
        f = lambda o=o, x=x, c=c, wsrc=wsrc, ab=ab, mwv=mwv, clv=clv: ext.og_run(wsrc, x, o, c[0], c[1], c[2], c[3], c[4], NODBG, ab, mwv, clv)
    elif kind == "ol":
        f = lambda o=o, x=x, c=c: ext.ol_run(W, x, o, c[0])
    elif kind == "mm":
        f = lambda o=o, x=x: torch.mm(x, W.t(), out=o)
    elif kind == "lt":
        lay = c[0]
        cfg = torch.tensor(c[1:] + [32 << 20], dtype=torch.int64); keep.append(cfg)
        wl = WT if lay & 1 else W
        f = lambda o=o, x=x, cfg=cfg, wl=wl, lay=lay: ext.lts_run(x, wl, o, cfg, LTWS, lay)
    else:
        raise SystemExit("kind " + kind)
    try:
        o.fill_(float('nan')); f(); torch.cuda.synchronize()
    except RuntimeError as e_:
        print("skip", m, kind, c, str(e_)[:200]); continue
    if kind == "og" and len(c) > 5 and (c[5] & 15):
        exact, err, nan = True, -1.0, False
        groups.setdefault(m, []).append((f"{kind}{tuple(c)} (ablation)", graph(f), f)); continue
    err = float((o.double() - refo).norm() / refo.norm())
    exact = bool(torch.equal(o[prow], refo[prow].to(torch.bfloat16))) if len(prow) else True
    nan = bool(torch.isnan(o).any())
    groups.setdefault(m, []).append((f"{kind}{tuple(c)} err={err:.1e} probes({len(prow)})={'exact' if exact else 'WRONG'}{' NAN' if nan else ''}", graph(f), f))
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for m, items in groups.items():
        gs = [g for _, g, _ in items]
        res = [tg(gs + [gfix]) for _ in range(int(os.environ.get("ROUNDS", 3)))]
        tf = statistics.median(r[-1] for r in res)
        for i, (nm, _, _) in enumerate(items):
            v = [r[i] - tf for r in res]
            print(f"o m={m}: {statistics.median(v):6.2f}  (min {min(v):.2f} max {max(v):.2f})  {nm}", flush=True)
    if os.environ.get("OGTL"):
        for m, kind, c in cfgs:
            if kind != "og": continue
            x, refo, prow = inputs[m]
            o = torch.empty((m, 8192), dtype=torch.bfloat16, device='cuda')
            dbg = torch.zeros((256, 64), dtype=torch.int64, device='cuda')
            NT, NWG, KQ, STG, WP = c[:5]
            ab = c[5] if len(c) > 5 else 0
            mwv = c[6] if len(c) > 6 else 1
            clv = c[7] if len(c) > 7 else 1
            fn = lambda: ext.og_run(WPK if WP else W, x, o, NT, NWG, KQ, STG, WP, dbg, ab, mwv, clv)
            gr = graph(fn)
            rows = []
            for r in range(9):
                FL.sum(); dbg.zero_(); gr.replay(); torch.cuda.synchronize()
                d = dbg.cpu().double()
                t0 = d[:, 0].min()
                rows.append(d)
            d = rows[4]; d = d[d[:, 0] > 0]; t0 = d[:, 0].min()
            st = (d[:, 0] - t0) / 1e3; en = (d[:, 1] - t0) / 1e3
            ncw = NWG * KQ
            arr = [((d[:, 2 + w * 16: 2 + w * 16 + 16] - t0) / 1e3) for w in range(min(ncw, 3))]
            le = (d[:, 50:50 + ncw] - t0) / 1e3
            msg = f"TL m={m} og{tuple(c)}: start max {st.max():.2f} | "
            for w, a in enumerate(arr):
                a = a.clone(); a[a < -1e5] = float('nan')
                ks = [s for s in range(16) if not torch.isnan(a[:, s]).all()]
                msg += f"wg{w} kblk-ready med " + " ".join(f"{float(a[:, s].nanmedian()):.2f}" for s in ks) + " | "
            stg = (d[:, 60] - t0) / 1e3
            msg += f"loopend med {float(le.median()):.2f} max {float(le.max()):.2f} | staged med {float(stg.median()):.2f} | end med {float(en.median()):.2f} max {float(en.max()):.2f}"
            print(msg, flush=True)
