# sab (src/sab.cu) on the local GPU: exactness (probe rows aimed at escape columns, every escape column of a few warps)
# + cold-L2 graph timing (judge-like: replay after an L2 flush, trivial-graph cost removed), optionally next to wq / ol.
# usage (container): python sabtest.py layer:m:R,SG,WK,RG,S,OPT ... [layer:m:wq:NT,NWG,CL,WS,XS,DP,KQ,SO] [layer:m:ol]
# env: PTXV=1 (ptxas -v), NOTIME=1 (exactness only), REPS (default 41), ROUNDS (default 3)
import os, sys, statistics, torch, importlib.util, fcntl, time
sys.path.insert(0, '/work/muse_bf16_proj')
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m32c')
import reference as ref
from sabpack import sab_pack, sab_geom, sab_pack_dyn
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ROOT = '/work/muse_bf16_proj/'
specs = []
for a in sys.argv[1:]:
    p = a.split(':')
    layer, m = p[0], int(p[1])
    if p[2] == 'wq':
        specs.append((layer, m, 'wq', tuple(int(v) for v in p[3].split(','))))
    elif p[2] == 'ol':
        specs.append((layer, m, 'ol', (32,)))
    else:
        specs.append((layer, m, 'sab', tuple(int(v) for v in p[2].split(','))))
W = ref.generate_weights(ref.WEIGHTS_SEED)
sab_l = []
for layer, m, kind, c in specs:
    if kind != 'sab':
        continue
    R, SG, WK, RG, S, OPT = c
    N, K = W[layer].shape
    if OPT & 8192:
        t = f"Y({R}, {SG}, {WK}, {RG}, {S}, {K // (32 * S)}, {OPT & 8191})"
    else:
        KG = sab_geom(N, K, R, WK, RG, S, bool(OPT & 1024))["KG"]
        t = f"X({R}, {SG}, {WK}, {RG}, {S}, {KG}, {OPT})"
    if t not in sab_l: sab_l.append(t)
need_wq = any(k == 'wq' for _, _, k, _ in specs)
need_ol = any(k == 'ol' for _, _, k, _ in specs)
src = ("#define SAB_LIST(X) " + " ".join(t for t in sab_l if t[0] == "X") + "\n#define SABD_LIST(Y) " +
       " ".join(t for t in sab_l if t[0] == "Y") + "\n" + open(ROOT + 'src/sab.cu').read())
cpp = ("void sab_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base, int64_t R, int64_t SG, int64_t WK, int64_t RG, int64_t S, int64_t OPT);\n"
       "int64_t sab_smem(int64_t R, int64_t SG, int64_t WK, int64_t RG, int64_t S, int64_t OPT);\n")
funcs = ["sab_run", "sab_smem"]
if need_wq:
    wql = sorted({f"X({c[0]}, {c[1]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, {c[6]})" for _, _, k, c in specs if k == 'wq'})
    src += "\n#define WQ_LIST(X) " + " ".join(wql) + "\n" + open(ROOT + 'src/wq.cu').read()
    cpp += "void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl);\n"
    funcs.append("wq_run")
if need_ol:
    src += "\n" + open(ROOT + 'src/ol.cu').read()
    cpp += "void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);\n"
    funcs.append("ol_run")
flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"]
TL = bool(os.environ.get("TL"))
if TL:
    flags.append("-DSAB_TL")
    if os.environ.get("TLC"): flags.append("-DSAB_TLC")
    cpp += "torch::Tensor sab_tl_get(int64_t n);\nvoid sab_tl_clear();\n"
    funcs += ["sab_tl_get", "sab_tl_clear"]
if os.environ.get("PTXV"): flags.append("-Xptxas=-v")
t0 = time.time()
name = "sabt_" + str(abs(hash(src + cpp + " ".join(flags))) % 10**10)
ext = load_inline(name, cpp_sources=cpp, cuda_sources=src, functions=funcs, extra_cuda_cflags=flags,
                  extra_ldflags=["-lcuda"], verbose=bool(os.environ.get("PTXV")))
print(f"compiled in {time.time() - t0:.0f}s", flush=True)
sub = None
if need_wq:
    spec_ = importlib.util.spec_from_file_location('sub', ROOT + 'sub_v82.py'); sub = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(sub)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')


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


def make_x(layer, m, w, ecols):
    """random x with probe rows (one power-of-two entry) at escape columns and random columns"""
    K = w.shape[1]
    x = ref.generate_input(m, layer, seed=11)["x"].clone()
    g = torch.Generator(device='cuda').manual_seed(5)
    for i in range(0, m, 2):
        cc = ecols[(i // 2) % len(ecols)] if (i // 2) % 2 == 0 and len(ecols) else int(torch.randint(K, (1,), generator=g, device='cuda'))
        x[i] = 0
        x[i, cc] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    return x


z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep, groups, cache = [], {}, {}
bad = 0
for layer, m, kind, c in specs:
    w = W[layer]
    N, K = w.shape
    if kind == 'sab':
        R, SG, WK, RG, S, OPT = c
        key = (layer, R, WK, RG, S, bool(OPT & 128), bool(OPT & 256), bool(OPT & 1024), bool(OPT & 2048), bool(OPT & 8192))
        if key not in cache:
            t1 = time.time()
            if OPT & 8192:
                cache[key] = sab_pack_dyn(w, R, WK, RG, S)
            else:
                cache[key] = sab_pack(w, R, WK, RG, S, desc=bool(OPT & 128), xrot=bool(OPT & 256), uneven=bool(OPT & 1024), ein=bool(OPT & 2048))
            pk = cache[key]
            print(f"pack {key}: {time.time() - t1:.1f}s, escapes {pk['nesc']} (max {pk['nesc_max']} per warp), base {pk['base']}, "
                  f"CTAs {pk['ncta']} x {pk['NW']} warps, KG {pk['KG']}, smem {ext.sab_smem(R, SG, WK, RG, S, OPT)}", flush=True)
        pk = cache[key]
        # escape columns of the packed matrix (cols where |w| is tiny)
        a = w.float().abs()
        ecols = (torch.argsort(a.flatten())[:64] % K).tolist()
        x = make_x(layer, m, w, ecols)
        o = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
        f = (lambda o=o, x=x, pk=pk, c=c: ext.sab_run(pk["units"], x, o, pk["esc"], pk["base"], *c))
        nm = f"sab{c}"
    elif kind == 'wq':
        NT, NWG, CL, WS, XS, DP, KQ, SO = c[:8]
        XPF = c[8] if len(c) > 8 else 0
        if ('nat', layer) not in cache:
            cache[('nat', layer)] = sub.compress_nat(w.contiguous())
        cn = cache[('nat', layer)]
        KB = cn["KB"]
        un = sub.wg_units(cn["units"], NWG)
        if SO: un = sub.wq_stream(un, KB, CL)
        esc = sub.plan_wq(cn["S"], KB, NWG, CL, cn["rows"].cpu(), cn["cols"].cpu(), cn["hb"].cpu(), KQ).cuda()
        a = w.float().abs()
        ecols = (torch.argsort(a.flatten())[:64] % K).tolist()
        x = make_x(layer, m, w, ecols)
        o = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
        ad = ((DP % 20) << 16) | (KQ << 20) | (SO << 24) | ((DP // 20) << 25) | (XPF << 28)
        keep += [un, esc]
        f = (lambda o=o, x=x, un=un, esc=esc, KB=KB, base=cn["base"], c=c, ad=ad: ext.wq_run(un, x, o, esc, KB, base, c[0], c[1], c[2], c[3], c[4], nodbg, ad))
        nm = f"wq{c}"
    else:
        a = w.float().abs()
        ecols = (torch.argsort(a.flatten())[:64] % K).tolist()
        x = make_x(layer, m, w, ecols)
        o = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
        wc = w.contiguous(); keep.append(wc)
        f = (lambda o=o, x=x, wc=wc: ext.ol_run(wc, x, o, 32))
        nm = "ol(32)"
    try:
        o.fill_(float('nan')); f(); torch.cuda.synchronize()
    except RuntimeError as e:
        print(f"{layer} m={m} {nm}: FAILED {str(e)[:200]}", flush=True); bad += 1; continue
    refo = x.double() @ w.double().t()
    err = float((o.double() - refo).norm() / refo.norm())
    prow = ((x != 0).sum(1) == 1).nonzero().flatten()
    exact = bool(torch.equal(o[prow], refo[prow].to(torch.bfloat16))) if len(prow) else True
    finite = bool(torch.isfinite(o.float()).all())
    if not (exact and finite and err < 5e-3): bad += 1
    print(f"{layer} m={m} {nm}: err {err:.2e} probe rows {len(prow)} exact {exact} finite {finite}", flush=True)
    keep += [o, x]
    if TL and kind == 'sab':
        nct = pk["ncta"]
        runs = []
        with open('/work/.gpu.lock', 'w') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            for r in range(9):
                ext.sab_tl_clear(); FL.sum(); torch.cuda.synchronize()
                f(); torch.cuda.synchronize()
                d = ext.sab_tl_get(nct)[:nct * 8].view(nct, 8).double()
                t0_ = d[:, 0].min()
                d[:, :6] = (d[:, :6] - t0_) / 1e3
                d[:, 7] = (d[:, 7] - t0_) / 1e3
                runs.append(d)
        if os.environ.get("TLC"):   # cycle deltas within each CTA (median over CTAs and runs)
            raw = []
            with open('/work/.gpu.lock', 'w') as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                for r in range(9):
                    ext.sab_tl_clear(); FL.sum(); torch.cuda.synchronize()
                    f(); torch.cuda.synchronize()
                    tt = ext.sab_tl_get(nct)
                    raw.append(torch.cat([tt[:nct * 8].view(nct, 8), tt[nct * 8:].view(nct, 32)], dim=1).double())
            q = torch.stack(raw)
            nw_ = pk["NW"]
            wl = q[:, :, 8:8 + nw_]
            wmax = wl.max(dim=2).values
            wmin = wl.min(dim=2).values
            def dv(v):
                v = v.flatten(); v = v[(v > -1e8) & (v < 1e8)]
                return f"{float(v.median()):.0f}" if v.numel() else "-"
            print(f"   TLC {nm} cycles: warp loop-end spread (max - min) {dv(wmax - wmin)} | last warp end -> summed {dv(q[:, :, 7] - wmax)} | warp0 end -> last warp end {dv(wmax - q[:, :, 3])}", flush=True)
        if os.environ.get("TLG"):   # globaltimer: kernel end = max over CTAs of the slowest warp vs of the mean warp
            raw = []
            with open('/work/.gpu.lock', 'w') as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                for r in range(9):
                    ext.sab_tl_clear(); FL.sum(); torch.cuda.synchronize()
                    f(); torch.cuda.synchronize()
                    tt = ext.sab_tl_get(nct)
                    raw.append(torch.cat([tt[:nct * 8].view(nct, 8), tt[nct * 8:].view(nct, 32)], dim=1).double())
            nw_ = pk["NW"]
            res = []
            for qq in raw:
                t0_ = qq[:, 0].min()
                wl = (qq[:, 8:8 + nw_] - t0_) / 1e3
                res.append((float(wl.max()), float(wl.mean(dim=1).max()), float(wl.max(dim=1).values.median()), float(wl.mean(dim=1).median()), float(wl.min())))
            r_ = torch.tensor(res).median(dim=0).values.tolist()
            print(f"   TLG {nm} us: last warp {r_[0]:.2f} | max over CTAs of mean warp {r_[1]:.2f} | median CTA slowest warp {r_[2]:.2f} | median CTA mean warp {r_[3]:.2f} | first warp {r_[4]:.2f}", flush=True)
            def dl(a_, b_):
                v = (q[:, :, b_] - q[:, :, a_]).flatten(); v = v[(v > 0) & (v < 1e8)]
                return f"{float(v.median()):.0f}" if v.numel() else "-"
            if os.environ.get("TLC"): print(f"   TLC {nm} cycles: prologue {dl(0, 1)} | first {dl(1, 2)} | loop {dl(2, 3)} | loopend->red {dl(3, 4)} | red->summed {dl(4, 7)} | summed->end {dl(7, 5)}", flush=True)
        d = torch.stack(runs).median(dim=0).values
        def col(k):
            v = d[:, k]
            return f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"
        d[:, 7] = torch.where(d[:, 7] > 0, d[:, 7], d[:, 7])
        print(f"   TL {nm}: start {col(0)} | prologue {col(1)} | first {col(2)} | loopend {col(3)} | red {col(4)} | summed {col(7)} | end {col(5)}", flush=True)
    if not os.environ.get("NOTIME"):
        groups.setdefault((layer, m), []).append((nm, graph(f)))
if groups:
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for (layer, m), items in groups.items():
            gs = [g for _, g in items]
            res = [tg(gs + [gfix]) for _ in range(int(os.environ.get("ROUNDS", 3)))]
            tf = statistics.median(r[-1] for r in res)
            for i, (nm, _) in enumerate(items):
                v = [r[i] - r[-1] for r in res]
                print(f"  {layer} m={m} {nm:34s} t {statistics.median(v):6.2f} us  (rounds {' '.join(f'{q:.2f}' for q in v)})", flush=True)
print("bad", bad)
