# agent_router2: generate the H200 check-run probe (scratch/agent_router2/probe_rq.py).
# kernel_fn is plain torch (passes the 9 tests); prepare() builds the router kernels (current picks + rq), checks
# every candidate (FP64 reference, probe rows, bitwise one-hot rows), times them judge-style (CUDA graph of one
# launch, cold L2, alternating order, minus a trivial-kernel graph) and re-prints the result lines at exit.
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

F32 = [(32, 1), (16, 1), (8, 1), (16, 2)]
Z1 = [(16, 0), (8, 0), (16, 1)]
ZC = [  # (MT, S, WK, P, OPT, WR, MINB); OPT 128 lo zero code, 136 +REPI, 2176 +x first, 4224 +spin, 384 one acc chain,
        # 640 / 896 no cluster sum (ablation), 1152 no mma (ablation), 1664 neither (ablation)
    (1, 16, 8, 4, 128, 1, 3), (1, 16, 8, 4, 2176, 1, 3), (1, 16, 8, 4, 4224, 1, 3), (1, 16, 8, 4, 136, 1, 3),
    (1, 16, 8, 16, 128, 1, 3), (1, 16, 4, 4, 128, 1, 4), (1, 8, 16, 4, 128, 1, 2), (1, 16, 8, 4, 137, 1, 3), (1, 16, 8, 1, 128, 1, 3),
    (1, 16, 8, 4, 640, 1, 3), (1, 16, 8, 4, 1152, 1, 3), (1, 16, 8, 4, 1664, 1, 3),
    (2, 16, 8, 4, 128, 1, 3), (2, 16, 8, 8, 128, 1, 3), (2, 16, 8, 4, 2176, 1, 3), (2, 16, 8, 4, 136, 1, 3),
    (2, 16, 4, 4, 128, 1, 4), (2, 16, 8, 4, 640, 1, 3), (2, 16, 8, 4, 137, 1, 3),
    (4, 16, 8, 8, 128, 1, 3), (4, 16, 8, 8, 384, 1, 3), (4, 16, 8, 8, 2432, 1, 3), (4, 16, 8, 4, 384, 1, 3),
    (4, 16, 8, 16, 384, 1, 3), (4, 16, 8, 8, 896, 1, 3),
]
ZS = [(1, 1, 8, 8, 4, 0, 3), (1, 1, 4, 16, 4, 0, 2), (1, 1, 4, 16, 4, 8, 2), (1, 2, 8, 8, 4, 0, 3)]
RRT = [(1, 16, 8, 1, 0), (1, 16, 8, 4, 9), (2, 16, 8, 4, 9), (2, 16, 8, 4, 11), (4, 16, 4, 4, 0)]
RRZ = [(1, 16, 8, 4, 128, 1), (2, 16, 8, 4, 128, 1), (2, 16, 8, 4, 160, 1), (4, 16, 8, 8, 425, 1)]
SP = [  # stream probe (label, ctas, NW, U, MODE, CL): 6.8 / 8.4 MB all-at-t0 streams, + CTA sum, + cluster push
    ("6.8M", 416, 8, 4, 0, 1), ("6.8M", 416, 8, 4, 2, 1), ("6.8M", 416, 8, 4, 10, 4), ("6.8M", 416, 8, 4, 10, 8),
    ("8.4M", 512, 8, 4, 0, 1), ("8.4M", 256, 16, 4, 0, 1),
]
# per m: candidates (kind, cfg); kind in rt14 f32 z1 rrt rrz rtc2 zc zs
CANDS = {
    1: [("rt14", ())] + [("f32", c) for c in F32] + [("z1", c) for c in Z1] + [("zc", (1, 16, 8, 4, 2176, 1, 3))],
    8: [("rrt", RRT[0]), ("rrt", RRT[1]), ("rrz", RRZ[0])] + [("zc", c) for c in ZC if c[0] == 1] + [("zs", c) for c in ZS if c[1] == 1],
    16: [("rrt", RRT[2]), ("rrt", RRT[3]), ("rrz", RRZ[1]), ("rrz", RRZ[2])] + [("zc", c) for c in ZC if c[0] == 2] + [("zs", c) for c in ZS if c[1] == 2],
    32: [("rtc2", (32, 16, 4, 64)), ("rtc2", (32, 16, 8, 64)), ("rrz", RRZ[3]), ("rrt", RRT[4])] + [("zc", c) for c in ZC if c[0] == 4],
}


def cuda_source():
    defs = ('#define RQ_F32_LIST ' + ' '.join(f'X({a}, {b})' for a, b in F32) + '\n'
            + '#define RQ_Z1_LIST ' + ' '.join(f'X({a}, {b})' for a, b in Z1) + '\n'
            + '#define RQ_ZC_LIST ' + ' '.join('X(' + ', '.join(str(v) for v in c) + ')' for c in ZC) + '\n'
            + '#define RQ_ZS_LIST ' + ' '.join('X(' + ', '.join(str(v) for v in c) + ')' for c in ZS) + '\n'
            + '#define RRT_LIST ' + ' '.join('RRTX(' + ', '.join(str(v) for v in c) + ')' for c in RRT) + '\n'
            + '#define RRZ_LIST ' + ' '.join('RRZW(' + ', '.join(str(v) for v in c) + ')' for c in RRZ) + '\n')
    sp_list = []
    for _, ctas, nw, u, mode, cl in SP:
        if (u, mode, nw) not in sp_list:
            sp_list.append((u, mode, nw))
    defs += '#define SP_LIST(X) ' + ' '.join(f'X({u}, {mode}, {nw})' for u, mode, nw in sp_list) + '\n'
    rtc2 = open(HERE + '/ref_rtc2.cu').read()
    full = "RTC2L(64, 8, 8) RTC2L(64, 8, 6) RTC2L(64, 16, 8) RTC2L(64, 4, 8) RTC2L(32, 16, 4) RTC2L(32, 16, 8) RTC2L(32, 8, 8)"
    assert full in rtc2
    rtc2 = rtc2.replace(full, "RTC2L(32, 16, 4) RTC2L(32, 16, 8)")
    rtc2 = rtc2.replace("  RTC2L(16, 16, 4) RTC2L(16, 8, 8)\n", "")
    srcs = [open(HERE + '/ref_rt14.cu').read(), open(HERE + '/ref_rrt.cu').read(), open(HERE + '/ref_rrz.cu').read(), rtc2,
            open(ROOT + '/src/rq.cu').read(), open(HERE + '/ref_sp.cu').read()]
    return defs + '\n'.join(srcs)


CPP = """
void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);
void rrz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t base_hi, int64_t base_lo, int64_t WR);
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);
void rq_f32_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t RPC);
void rq_z1_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t HZC, int64_t base_hi, int64_t base_lo);
void rq_zc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t WR, int64_t MINB, int64_t base_hi, int64_t base_lo);
void rq_zs_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t MH, int64_t CS, int64_t WK, int64_t P, int64_t OPT, int64_t MINB, int64_t base_hi, int64_t base_lo);
std::vector<int64_t> rq_info(int64_t kind, int64_t a, int64_t b, int64_t c, int64_t d, int64_t e, int64_t f, int64_t g);
void sp_run(torch::Tensor w, torch::Tensor rec, torch::Tensor out, int64_t U, int64_t MODE, int64_t NW, int64_t ctas, int64_t CL);
"""

HOST = open(HERE + '/rq_host.py').read()

TEMPLATE = r'''# okc: problem=muse_bf16_proj
"""probe_rq (agent_router2): router m = 1 / 8 / 16 / 32 kernels (current picks vs src/rq.cu) timed on the judge GPU.
kernel_fn is plain torch; everything else happens in prepare()."""
import os
import statistics
import time
import atexit
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]

class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str

class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


CUDA_SRC = r"""@@CU@@"""
CPP_SRC = r"""@@CPP@@"""
CANDS = @@CANDS@@
SP = @@SP@@

# ---- host packing (scratch/agent_router2/rq_host.py) ----
@@HOST@@
# ---- probe ----
_OUT = []
atexit.register(lambda: print("\n".join(["[RQ-END]"] + _OUT), flush=True))


def _p(line):
    _OUT.append(line)
    print(line, flush=True)


def _graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _inputs(m, seed, outliers, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((m, 8192), generator=g, device=dev)
    if outliers:
        idx = torch.randperm(8192, generator=g, device=dev)[:81]
        x[:, idx] *= 30
    pr = torch.rand((m,), generator=g, device=dev) < 0.125
    if m >= 8:
        pr[torch.randint(m, (1,), generator=g, device=dev)] = True
    cols = torch.randint(8192, (m,), generator=g, device=dev)
    sg = torch.randint(2, (m,), generator=g, device=dev) * 2 - 1
    pw = torch.randint(3, 8, (m,), generator=g, device=dev)
    spike = torch.zeros_like(x).scatter_(1, cols[:, None], (sg * 2.0 ** pw).float()[:, None])
    return torch.where(pr[:, None], spike, x).to(torch.bfloat16)


def _check(fn, m, w, hi, lo, fp32, dev):
    """FP64 rel L2 < 2e-5 (normal and outlier inputs), every row < 1e-4, probe rows < 1e-3, and all-one-hot inputs
    bitwise equal to fp32 2^p (hi + lo) (or 2^p w for an FP32 kernel)."""
    worst = 0.0
    for sd in (7, 11):
        for outl in (False, True):
            x = _inputs(m, sd, outl, dev)
            out = torch.full((m, 256), float("nan"), device=dev)
            fn(x, out)
            torch.cuda.synchronize()
            ref = x.double() @ w.double().t()
            err = float((out.double() - ref).norm() / ref.norm())
            rows = (out.double() - ref).norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
            worst = max(worst, err)
            if not (err < 2e-5 and float(rows.max()) < 1e-4):
                return False, f"err {err:.2e} row {float(rows.max()):.2e}"
    g = torch.Generator(device=dev).manual_seed(9)
    cols = torch.randint(8192, (m,), generator=g, device=dev)
    vals = ((torch.randint(2, (m,), generator=g, device=dev) * 2 - 1) * 2.0 ** torch.randint(3, 8, (m,), generator=g, device=dev)).float()
    xo = torch.zeros((m, 8192), device=dev)
    xo[torch.arange(m, device=dev), cols] = vals
    out = torch.full((m, 256), float("nan"), device=dev)
    fn(xo.to(torch.bfloat16), out)
    torch.cuda.synchronize()
    exp = vals[:, None] * (w if fp32 else (hi.float() + lo.float()))[:, cols].t()
    if not bool(torch.equal(out, exp)):
        return False, f"one-hot not exact ({int((out != exp).sum())} mismatches)"
    return True, f"err {worst:.1e}"


def _probe(dev, w, hi, lo, t_start):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("rq_probe_v1", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["rt14_run", "rrt_run", "rrz_run", "rtc2_run", "rq_f32_run", "rq_z1_run", "rq_zc_run", "rq_zs_run", "rq_info", "sp_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    _p(f"[RQ] {torch.cuda.get_device_name(dev)} compiled {time.time() - t0:.0f}s")
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)

    def tg(gs, reps=41):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record()
                ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

    z = torch.zeros(1, device=dev)
    gfix = _graph(lambda: z.add_(1))
    # stream floors (in-run calibration)
    Wsp = torch.zeros(64 << 20, dtype=torch.uint8, device=dev)
    rec = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
    osp = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
    gsp = [_graph(lambda c=c: ext.sp_run(Wsp, rec, osp, c[3], c[4], c[2], c[1], c[5])) for c in SP]
    res = [tg(gsp + [gfix]) for _ in range(5)]
    tf = statistics.median(r[-1] for r in res)
    for i, c in enumerate(SP):
        _p(f"[RQ] SP {c[0]} ctas={c[1]} NW={c[2]} U={c[3]} mode={c[4]} CL={c[5]} t={statistics.median(r[i] - r[-1] for r in res):.2f}")
    _p(f"[RQ] gfix {tf:.2f}")
    del gsp
    # cluster co-residency on this GPU
    for kind, c in [kc for m_ in CANDS for kc in CANDS[m_]]:
        if kind in ("zc", "zs"):
            inf = list(ext.rq_info(2 if kind == "zc" else 3, *c))
            _p(f"[RQ] info {kind}{c}: regs {inf[0]} spill {inf[1]} maxclusters {inf[2]} ctas/SM {inf[3]} (needs {16 // c[5] if kind == 'zc' else 32})")
        elif kind in ("f32", "z1"):
            inf = list(ext.rq_info(0 if kind == "f32" else 1, c[0], c[1], 0, 0, 0, 0, 0))
            _p(f"[RQ] info {kind}{c}: regs {inf[0]} spill {inf[1]} ctas/SM {inf[2]}")
    pk = {}

    def P(key, fn):
        if key not in pk:
            pk[key] = fn()
        return pk[key]

    def runner(kind, c, m):
        mt = 1 if m <= 8 else 2 if m <= 16 else 4
        if kind == "rt14":
            return lambda x, out: ext.rt14_run(w, x, out)
        if kind == "f32":
            return lambda x, out: ext.rq_f32_run(P(("f32", c), lambda: pack_f32(w, c[0], c[1])), x, out, c[0], c[1])
        if kind == "z1":
            def f(x, out):
                blk, bh, bl = P(("z1", c[0], c[1] & 1), lambda: pack_z1(hi, lo, c[0], bool(c[1] & 1)))
                ext.rq_z1_run(blk, x, out, c[0], c[1], bh, bl)
            return f
        if kind == "rrt":
            return lambda x, out: ext.rrt_run(P(("rrt", c[1], c[2]), lambda: rrt_units(hi, lo, c[1], c[2])), x, out, c[0], c[1], c[2], c[3] | (c[4] << 8))
        if kind == "rrz":
            def f(x, out):
                u, bh, bl = P(("z13", c[1], c[2], c[5]), lambda: pack_z13(hi, lo, c[1], c[2], c[5], True))
                ext.rrz_run(u, x, out, c[0], c[1], c[2], c[3] | (c[4] << 8), bh, bl, c[5])
            return f
        if kind == "rtc2":
            return lambda x, out: ext.rtc2_run(P("rtc2", lambda: rtc2_pack(hi, lo)), x, out, c[0], c[1], c[2], c[3])
        if kind == "zc":
            def f(x, out):
                u, bh, bl = P(("z13", c[1], c[2], c[5]), lambda: pack_z13(hi, lo, c[1], c[2], c[5], True))
                ext.rq_zc_run(u, x, out, *c, bh, bl)
            return f
        if kind == "zs":
            def f(x, out):
                u, bh, bl = P(("zs", c[2], c[3]), lambda: pack_zs(hi, lo, c[2], c[3]))
                ext.rq_zs_run(u, x, out, *c, bh, bl)
            return f
        raise ValueError(kind)

    abl = lambda kind, c: kind == "zc" and (c[4] & 1536) != 0   # ablations: wrong outputs by design, timed only
    for m in (1, 8, 16, 32):
        if time.time() - t_start > 230:
            _p(f"[RQ] m={m} skipped (time)")
            continue
        named, keep = [], []
        for kind, c in CANDS[m]:
            nm = f"{kind}{c}"
            try:
                fn = runner(kind, c, m)
                if abl(kind, c):
                    xx = _inputs(m, 3, False, dev); oo = torch.empty((m, 256), device=dev); fn(xx, oo); torch.cuda.synchronize()
                    ok, msg = True, "ablation"
                else:
                    ok, msg = _check(fn, m, w, hi, lo, kind in ("rt14", "f32"), dev)
            except Exception as e:
                ok, msg = False, str(e)[:120]
            if not ok:
                _p(f"[RQ] m={m} {nm} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev)
            out = torch.empty((m, 256), device=dev)
            keep += [x, out]
            named.append((nm + (" ABL" if abl(kind, c) else ""), _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        gs = [g for _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs) for _ in range(9)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm))
        _p(f"[RQ] == m={m} (gfix {tf:.2f}; t = graph - gfix, median of 9 rounds x 41 [min..max])")
        for t, a, b, nm in sorted(rows):
            _p(f"[RQ] m={m} {t:5.2f} [{a:5.2f}..{b:5.2f}] {nm}")
        del named, gs
    _p(f"[RQ] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    dev = weights["qkv_gate"].device
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    try:
        _probe(dev, r, hi, lo, t_start)
    except Exception as e:
        _p(f"[RQ] probe failed: {str(e)[:300]}")
    torch.cuda.synchronize()
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
'''

src = (TEMPLATE.replace('@@CU@@', cuda_source()).replace('@@CPP@@', CPP).replace('@@CANDS@@', repr(CANDS))
       .replace('@@SP@@', repr(SP)).replace('@@HOST@@', HOST))
out = HERE + '/probe_rq.py'
open(out, 'w').write(src)
print('wrote', out, len(src))
