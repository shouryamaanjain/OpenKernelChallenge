# qb3 (src/m32qb3.cu) local test (from qbtest.py, v2): exactness + judge-style timing against the v102 rd picks for qkv m = 1 / 8 / 16.
# Exactness: (1) one-hot probe rows on EVERY distinct escape column of qkv (batches of m rows; every main and extra-strip
# escape record is exercised), bitwise vs the bf16-rounded FP64 reference; (2) judge-like inputs (rel L2 <= 1e-2, rows
# <= 5e-2 with the 0.1 floor, probe rows <= 1e-3), repeated; (3) CUDA-graph replays of all configs interleaved (the LL
# tags are reset per call), bitwise after every replay; off-bucket m too.
# usage (container, GPU lock): python scratch/agent_m32/qbtest.py [m,...]
#   env CFGS ("CP:XS:ABL,..."; ABL bits 1/2 diagnostics, 4 XF, 8 staggered polling), TLC (timeline configs, same form), TL=1 (timelines), NOBASE=1 (no rd baseline), NOTIME=1, NOCHK=1, REPS, ROUNDS,
#   NEAR ("3,9,13": off-bucket m checked), SRC (kernel file, default src/m32qb3.cu)
import os, sys, time, statistics, importlib.util, hashlib
import torch
sys.path.insert(0, '/work/muse_bf16_proj')
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m32')
import reference as ref
from torch.utils.cpp_extension import load_inline
import qb_host
ROOT = '/work/muse_bf16_proj'
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ms = [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "1,8,16").split(',')]
def _cfg(v):
    t = tuple(int(u) for u in v.split(':'))
    return t + (0,) * (4 - len(t))                    # (CP, XS, ABL, PU)


CFGS = [_cfg(v) for v in os.environ.get("CFGS", "2:1:0,2:1:8:3,2:1:8:4,2:1:13").split(',')]
TLC = [_cfg(v) for v in os.environ.get("TLC", "2:1:8:3").split(',') if v] if os.environ.get("TL") else []
NEAR = [int(v) for v in os.environ.get("NEAR", "3,9,13").split(',') if v]


def mt_of(m):
    return 1 if m <= 8 else 2


def exact_cfgs():
    return [c for c in CFGS if not (c[2] & 3)]


allm = sorted(set(ms) | set(NEAR))
cfgs = sorted({(mt_of(m), cp, xs, 8, a) for m in allm for (cp, xs, a, _) in CFGS + TLC})
src = "#define QB3_LIST(X) " + " ".join("X(%d, %d, %d, %d, %d)" % c for c in cfgs) + "\n" + open(os.environ.get("SRC", ROOT + '/src/m32qb3.cu')).read()
t0 = time.time()
ext = load_inline("qb3_" + hashlib.md5(src.encode()).hexdigest()[:12],
                  cpp_sources="void qb3_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor escx, torch::Tensor ll, int64_t base, int64_t G, int64_t P, int64_t MT, int64_t CP, int64_t XS, int64_t ABL, torch::Tensor dbg, int64_t pu);",
                  cuda_sources=src, functions=["qb3_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                  verbose=os.environ.get("VERB") == "1")
print(f"compiled qb in {time.time() - t0:.0f}s", flush=True)
if os.environ.get("BUILDONLY"):
    sys.exit(0)
spec =importlib.util.spec_from_file_location('sub102', ROOT + '/sub_v102.py'); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
W = ref.generate_weights(int(os.environ.get('WSEED', ref.WEIGHTS_SEED)))
dev = 'cuda'
w = W["qkv_gate"].contiguous()
N, K = w.shape
XESC = int(os.environ.get("XESC", "0"))
if XESC:   # inject XESC escapes (exponents far outside the window) into extra strips 132 and 143: exercises bank 1 (32..63)
    gx = torch.Generator().manual_seed(5)
    w = w.clone()
    for strip in (132, 143):
        rr = strip * 16 + torch.randint(16, (XESC,), generator=gx)
        cx = torch.randperm(K, generator=gx)[:XESC]
        # large magnitudes (above the window; XTINY=1: also 2^-60, below the tensor-core alignment reach of rd's VE too)
        lo_v = 2.0 ** -60 if os.environ.get("XTINY") else 2.0 ** 10
        vals = torch.where(torch.rand(XESC, generator=gx) < 0.5, torch.full((XESC,), lo_v), torch.full((XESC,), -(2.0 ** 12)))
        w[rr.to(dev), cx.to(dev)] = vals.to(dev).to(torch.bfloat16)
wd = w.double()
comp = S.compress_bf16(w)
pk = qb_host.qb_pack3(comp)
ll = qb_host.qb_ll(MT=2)
nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
ucols = torch.unique(comp["cols"]).tolist()
nx = int((comp["rows"] >= 132 * 16).sum())
print(f"packed: {comp['rows'].numel()} escapes ({nx} in the extra strips), {len(ucols)} distinct columns; "
      f"max per main warp {pk['max_main']} (cap 16), per extra strip {pk['max_extra']} (cap 64), per piece {pk['max_piece']} (cap 32)", flush=True)


def qbfn(m, cp, xs, abl, pu=0, dbg=None):
    mt = mt_of(m)
    d = nodbg if dbg is None else dbg
    return lambda x, out: ext.qb3_run(pk["stream"], x, out, pk["esc"], pk["escx"], ll, comp["base"], 132, 11, mt, cp, xs, abl, d, pu)


def inputs(m, seed, outliers):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((m, K), generator=g, device=dev)
    if outliers:
        idx = torch.randperm(K, generator=g, device=dev)[: max(1, K // 100)]
        x[:, idx] *= 30
    pr = torch.rand((m,), generator=g, device=dev) < 0.125
    if m >= 8:
        pr[torch.randint(m, (1,), generator=g, device=dev)] = True
    cols = torch.randint(K, (m,), generator=g, device=dev)
    sg = torch.randint(2, (m,), generator=g, device=dev) * 2 - 1
    pw = torch.randint(3, 8, (m,), generator=g, device=dev)
    spike = torch.zeros_like(x).scatter_(1, cols[:, None], (sg * 2.0 ** pw).float()[:, None])
    return torch.where(pr[:, None], spike, x).to(torch.bfloat16)


def onehot(cols_, m):
    x = torch.zeros((m, K), device=dev)
    for i, c in enumerate(cols_[:m]):
        x[i, c] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    return x.to(torch.bfloat16)


def exact_ref(x):
    return (x.double() @ wd.t()).to(torch.bfloat16).double()


def check(fn, m):
    """every escape column (batches of m one-hot rows) bitwise; judge-like inputs x3 replays."""
    out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
    nbad = 0
    first = None
    for b0 in range(0, len(ucols), m):
        cs = ucols[b0:b0 + m]
        cs = cs + [int(v) for v in torch.randint(K, (m - len(cs),)).tolist()]
        x = onehot(cs, m)
        out.fill_(float("nan")); fn(x, out); torch.cuda.synchronize()
        d = (out.double() - exact_ref(x)).abs().nan_to_num(1e30)
        if float(d.max()) != 0.0:
            nbad += 1
            if first is None:
                first = (d > 0).nonzero()[:3].tolist()
    if nbad:
        return False, f"escape probes: {nbad} batches not exact (first bad (t, n) {first})"
    worst = 0.0
    for sd, outl in ((11, False), (13, True), (17, False)):
        x = inputs(m, sd, outl)
        rr = x.double() @ wd.t()
        for _ in range(3):
            out.fill_(float("nan")); fn(x, out); torch.cuda.synchronize()
            o = out.double()
            if not bool(torch.isfinite(o).all()):
                return False, "NaN/Inf"
            err = float((o - rr).norm() / rr.norm())
            rows = (o - rr).norm(dim=1) / torch.maximum(rr.norm(dim=1), 0.1 * rr.norm(dim=1).mean())
            pr = ((x != 0).sum(-1) == 1).nonzero().flatten()
            pe = float(((o[pr] - rr[pr]).norm(dim=1) / rr[pr].norm(dim=1)).max()) if len(pr) else 0.0
            worst = max(worst, err)
            if not (err <= 1e-2 and float(rows.max()) <= 5e-2 and pe <= 1e-3):
                return False, f"err {err:.2e} row {float(rows.max()):.2e} probe {pe:.2e}"
    return True, f"exact ({(len(ucols) + m - 1) // m} escape batches), relL2 {worst:.2e}"


def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize(); return g


if not os.environ.get("NOCHK"):
    allok = True
    for m in allm:
        for (cp, xs, a, pu) in exact_cfgs():
            ok, msg = check(qbfn(m, cp, xs, a, pu), m)
            allok &= ok
            print(f"CHECK qb3 m={m} MT={mt_of(m)} CP={cp} XS={xs} OPT={a} PU={pu}: {'OK' if ok else 'FAIL'} {msg}", flush=True)
    # graph replays, all configs interleaved (one shared LL buffer), bitwise after every replay
    gl = []
    for m in allm:
        for (cp, xs, a, pu) in exact_cfgs():
            x = onehot(ucols[(m * 7 + cp + a + pu) % len(ucols):][:m] + ucols[:m], m)
            out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
            r = exact_ref(x)
            gl.append((m, xs, x, out, r, graph(lambda fn=qbfn(m, cp, xs, a, pu), x=x, out=out: fn(x, out))))
    bad = 0
    for it in range(25):
        for (m, xs, x, out, r, g) in (gl if it % 2 == 0 else gl[::-1]):
            out.fill_(float("nan")); g.replay(); torch.cuda.synchronize()
            if float((out.double() - r).abs().nan_to_num(1e30).max()) != 0.0:
                bad += 1
    allok &= bad == 0
    print(f"CHECK graph replays: {len(gl)} graphs x 25 interleaved: {bad} not exact", flush=True)
    print(f"CHECK all: {'OK' if allok else 'FAIL'}", flush=True)
    del gl

if os.environ.get("NOTIME"):
    sys.exit(0)
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)


def tg(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


PICKS = {1: ('rd', 1, 1, 16, 1, 137447342197), 8: ('rd', 1, 1, 16, 1, 8389349), 16: ('rd', 2, 1, 4, 4, 8438883)}
base_run = None
if not os.environ.get("NOBASE"):
    from torch.utils.cpp_extension import load_inline as _li
    S.load_inline = lambda name, **kw: _li("m32rob_sub_v102", **kw)
    S.CANDS = {("qkv_gate", m): [PICKS[m]] for m in ms if m in PICKS}
    stb = S.prepare(W)
    base_run = lambda m, x, out: S._run(stb, "qkv_gate", PICKS[m], x, out)
z = torch.zeros(1, device=dev); gfix = graph(lambda: z.add_(1))
keep = []
for m in ms:
    named = []
    for (cp, xs, a, pu) in CFGS:
        if True:
            fn = qbfn(m, cp, xs, a, pu)
            nm = f"qb3 m={m} CP={cp} XS={xs} OPT={a} PU={pu}" + (" DIAG" if a & 3 else "")
            x = inputs(m, 3, False); out = torch.empty((m, N), dtype=torch.bfloat16, device=dev); keep += [x, out]
            named.append((nm, graph(lambda fn=fn, x=x, out=out: fn(x, out))))
    if base_run and m in PICKS:
        x = inputs(m, 3, False); out = torch.empty((m, N), dtype=torch.bfloat16, device=dev); keep += [x, out]
        named.append((f"v102 rd {PICKS[m]}", graph(lambda m=m, x=x, out=out: base_run(m, x, out))))
    gs = [g for _, g in named] + [gfix]
    tg(gs, 5)
    res = [tg(gs, int(os.environ.get("REPS", 41))) for _ in range(int(os.environ.get("ROUNDS", 5)))]
    print(f"== qkv m={m} (t = graph - gfix; gfix {statistics.median(r_[-1] for r_ in res):.2f}; median of rounds [min..max])")
    for i, (nm, _) in enumerate(named):
        v = [r_[i] - r_[-1] for r_ in res]
        print(f"  {statistics.median(v):6.2f} [{min(v):6.2f}..{max(v):6.2f}] {nm}", flush=True)
    if os.environ.get("TL"):
        for (cp, xs, abl, pu) in TLC:
            if True:
                dbg = torch.zeros(132 * 16, dtype=torch.int64, device=dev)
                fn = qbfn(m, cp, xs, abl, pu, dbg)
                x = inputs(m, 3, False); out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
                g = graph(lambda: fn(x, out))
                vals, rounds = [], []
                for _ in range(9):
                    dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
                    a_ = dbg.view(132, 16).double(); t0_ = a_[:, 0].min()
                    rounds.append(a_[:, 7].clone())
                    vals.append(torch.where(a_ > 0, (a_ - t0_) / 1e3, torch.full_like(a_, float("nan"))))
                v = torch.stack(vals).nanmedian(dim=0).values
                rr = torch.stack(rounds)

                def st3(k, sel=None):
                    col = v[:, k] if sel is None else v[sel, k]
                    col = col[~torch.isnan(col)]
                    return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
                comb = torch.tensor([c % 11 == 10 for c in range(132)], device=dev)
                rc = rr[:, comb]
                print(f"  TL CP={cp} XS={xs} OPT={abl} PU={pu}: unit0 {st3(1)} | xbar {st3(4)} | loop+VE {st3(2)} | publish {st3(6, ~comb)} | "
                      f"comb: xpre {st3(8, comb)} r1 {st3(9, comb)} polled {st3(10, comb)} combined {st3(6, comb)} (rounds med {float(rc.float().median()):.0f} max {int(rc.max())}) | end {st3(3)} "
                      f"(combiners {st3(3, comb)})", flush=True)
