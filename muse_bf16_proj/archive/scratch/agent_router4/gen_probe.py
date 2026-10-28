# agent_router4: generate the H200 check-run probe scratch/agent_router4/probe_rtz.py.
# kernel_fn is plain torch (passes the 9 tests); prepare() builds rtz (scratch/agent_router4/rtz.cu), the current router
# picks (rtc2 / rtw / rtws, trimmed instantiations) and a few ingress micro-benchmarks (mb.cu), checks every exact
# candidate (FP64 reference, all rows, probe-row tolerance, bitwise one-hot rows, epoch protocol run twice), times them
# judge-style (CUDA graph of one launch, 256 MB L2 flush before each replay, alternating order, minus a trivial-kernel
# graph), prints per-CTA timelines for a few configs, checks / times off-bucket m, and re-prints every result line at
# exit (the judge keeps only the last 16000 characters of the log).
# usage: python3 scratch/agent_router4/gen_probe.py ; local smoke test (container, takes the lock itself):
#   PROBE_FAST=1 python scratch/agent_router4/run_probe_local.py
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# rtz (RW, KBC, STG, NH, LDR, CL, ABL, OPT). LDR (copy issuers): 0 consumers, 1 helpers, 3 helpers first stages +
# consumers refills. OPT: 1 RS (A by ldmatrix), 64 cluster-attribute launch (CL = 1), 128 tile-fastest CTA order.
# ABL (timing only, inexact): 1 no wgmma, 2 no reds, 4 no W, 8 no x.
A1 = (1, 8, 8, 1, 3, 1, 0, 129)
B1 = (2, 8, 6, 2, 3, 1, 0, 129)
RTZ = {
    128: [A1, (1, 8, 8, 1, 3, 1, 0, 65), (1, 8, 8, 1, 3, 1, 0, 1), (1, 8, 8, 1, 3, 1, 0, 193), (1, 8, 8, 1, 0, 1, 0, 64),
          (1, 8, 8, 1, 0, 1, 0, 129), (1, 8, 8, 2, 1, 1, 0, 129), (1, 8, 8, 1, 3, 1, 0, 128), (1, 8, 8, 1, 0, 2, 0, 1),
          A1[:6] + (1, 129), A1[:6] + (3, 129), A1[:6] + (7, 129), A1[:6] + (11, 129), A1[:6] + (12, 129)],
    256: [B1, (2, 8, 6, 2, 3, 1, 0, 65), (2, 8, 6, 2, 3, 1, 0, 1), (2, 8, 6, 2, 3, 1, 0, 193), (2, 8, 7, 2, 3, 1, 0, 129),
          (2, 8, 6, 2, 1, 1, 0, 129), (2, 8, 6, 1, 0, 1, 0, 129), (2, 8, 6, 2, 3, 1, 0, 128), (2, 8, 6, 2, 3, 2, 0, 1),
          B1[:6] + (1, 129), B1[:6] + (3, 129), B1[:6] + (7, 129), B1[:6] + (11, 129), B1[:6] + (12, 129)],
}
BASE = {128: [('rtc2', (64, 8, 8, 64)), ('rtc2', (64, 8, 8, 128)), ('rtws', (128, 16, 8, 6))],
        256: [('rtw', (128, 32, 8, 6)), ('rtws', (64, 32, 4, 8)), ('rtwp', (128, 32, 8, 6))]}
TL = {128: [A1, (1, 8, 8, 1, 0, 1, 0, 64)], 256: [B1, (2, 8, 6, 2, 3, 1, 0, 65)]}
NEAR = [(33, 128), (100, 128), (129, 256), (200, 256)]
NEAR_RTZ = {128: [A1, (1, 8, 8, 1, 0, 1, 0, 64), (1, 8, 8, 1, 0, 1, 0, 129)], 256: [B1, (2, 8, 6, 2, 3, 1, 0, 65), (2, 8, 6, 1, 0, 1, 0, 129)]}


def inst_key(c):
    return c[:7] + (c[7] & ~64,)


def cuda_source():
    keys = []
    for m in RTZ:
        for c in RTZ[m]:
            k = inst_key(c)
            if k not in keys:
                keys.append(k)
    rtz = '#define RTZ_LIST ' + ' '.join('RTZL(' + ', '.join(str(v) for v in k) + ')' for k in keys) + '\n'
    rtz += open(HERE + '/rtz.cu').read()
    mb = open(HERE + '/mb.cu').read()
    mb = mb.replace('LDGL(4) LDGL(8) LDGL(16) LDGL(32) LDGL(64)', 'LDGL(32)')
    rtc2 = open(ROOT + '/src/rtc2.cu').read()
    full = ("RTC2L(64, 8, 8) RTC2L(64, 8, 6) RTC2L(64, 16, 8) RTC2L(64, 4, 8) RTC2L(32, 16, 4) RTC2L(32, 16, 8) RTC2L(32, 8, 8)\n"
            "  RTC2L(16, 16, 4) RTC2L(16, 8, 8)")
    assert full in rtc2
    rtc2 = rtc2.replace(full, "RTC2L(64, 8, 8)")
    rtw = open(ROOT + '/src/rtw.cu').read()
    full = ("RTWL(64, 64, 4) RTWL(64, 64, 8) RTWL(128, 64, 4) RTWL(64, 128, 4) RTWL(128, 128, 3) RTWL(64, 32, 8) RTWL(128, 32, 6)\n"
            "  RTWL(256, 32, 4) RTWL(256, 32, 5) RTWL(128, 32, 8) RTWL(192, 32, 5) RTWL(128, 48, 6)")
    assert full in rtw
    rtw = rtw.replace(full, "RTWL(128, 32, 6)")
    rtws = open(ROOT + '/src/rtws.cu').read()
    rtws = '#define RTWS_LIST RTWL(128, 16, 6) RTWL(64, 32, 8)\n' + rtws
    srcs = [rtz, mb, rtc2, '#undef RTWL\n', rtw, '#undef RTWL\n', rtws]
    s = '\n'.join(srcs)
    return s.replace('#include <torch/extension.h>\n', '').replace('#include <ATen/cuda/CUDAContext.h>\n', '')


CPP = """
void rtz_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT);
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);
void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void rtws_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void ing_run(torch::Tensor src, int64_t G, int64_t region, int64_t NCH, int64_t CH, int64_t SH, int64_t MC, torch::Tensor tl, torch::Tensor sink, int64_t NI);
void cpa_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void ldg_run(torch::Tensor src, int64_t G, int64_t region, int64_t NL, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH);
void red_run(torch::Tensor out, int64_t G, int64_t P, int64_t S, int64_t MODE, int64_t DELAY, torch::Tensor tl);
"""
FUNCS = ['rtz_run', 'rtc2_run', 'rtw_run', 'rtws_run', 'ing_run', 'cpa_run', 'ldg_run', 'red_run']

TEMPLATE = r'''# okc: problem=muse_bf16_proj
"""probe_rtz (agent_router4): router m = 128 / 256 on the judge GPU: rtz (cp.async-fed SS/RS wgmma, src in
scratch/agent_router4/rtz.cu) vs the current picks rtc2 / rtw / rtws, plus ingress micro-benchmarks. kernel_fn is plain
torch; everything else happens in prepare(). Result lines start with [RZ] and are re-printed at the end."""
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


CUDA_SRC = r"""#include <c10/cuda/CUDAStream.h>
namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }
@@CU@@"""
CPP_SRC = r"""@@CPP@@"""
FUNCS = @@FUNCS@@
RTZ = @@RTZ@@
BASE = @@BASE@@
TLC = @@TL@@
NEAR = @@NEAR@@
NEAR_RTZ = @@NEAR_RTZ@@

_OUT = []
atexit.register(lambda: print("\n".join(["[RZ-END]"] + _OUT), flush=True))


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


def _check(fn, m, w, hi, lo, dev, reps=2):
    """FP64 rel L2 < 2e-5 (normal and outlier inputs, each run `reps` times: the epoch protocol), every row < 1e-4 (judge
    row rule with the 0.1 floor), and all-one-hot inputs bitwise equal to fp32 2^p (hi + lo)."""
    worst = 0.0
    for sd in (7, 11):
        for outl in (False, True):
            x = _inputs(m, sd, outl, dev)
            ref = x.double() @ w.double().t()
            for _ in range(reps):
                out = torch.full((m, 256), float("nan"), device=dev)
                fn(x, out)
                torch.cuda.synchronize()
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
    exp = vals[:, None] * (hi.float() + lo.float())[:, cols].t()
    if not bool(torch.equal(out, exp)):
        return False, f"one-hot not exact ({int((out != exp).sum())} mismatches)"
    return True, f"err {worst:.1e}"


def _probe(dev, w, hi, lo, t_start):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("rtz_probe_v1", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=FUNCS,
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    pr = torch.cuda.get_device_properties(dev)
    _p(f"[RZ] {pr.name} SMs {pr.multi_processor_count} compiled {time.time() - t0:.0f}s")
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    FAST = bool(os.environ.get("PROBE_FAST"))
    RR, RN = (2, 5) if FAST else (7, 31)

    def tg(gs, reps):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record()
                ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]

    def tline(fn, tl, G, nst, reps=7):
        g = _graph(fn)
        vals = []
        for _ in range(reps):
            FL.sum(); g.replay(); torch.cuda.synchronize()
            a_ = tl[:G * nst].view(G, nst).double()
            vals.append((a_ - a_[:, 0].min()) / 1e3)
        del g
        return torch.stack(vals).median(dim=0).values

    z = torch.zeros(1, device=dev)
    gfix = _graph(lambda: z.add_(1))
    PK, SY = {}, {}

    def pk(key, f):
        if key not in PK:
            PK[key] = f()
        return PK[key]

    def sync(key):
        if key not in SY:
            SY[key] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
        return SY[key]

    def pack_rtz():   # [8 m64 tiles][128 kb][64 rows][64 k]: row 16 w + 8 h + g = (h ? lo : hi) of expert 32 tile + 8 w + g
        return torch.stack([hi.view(8, 4, 8, 128, 64), lo.view(8, 4, 8, 128, 64)], dim=2).permute(0, 4, 1, 2, 3, 5).contiguous().view(-1)

    def pack64():
        return torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)],
                           dim=2).contiguous().view(-1, 64)

    def pack_nc(nc):
        return torch.stack([hi.view(256 // nc, nc, 128, 64).permute(0, 2, 1, 3), lo.view(256 // nc, nc, 128, 64).permute(0, 2, 1, 3)],
                           dim=2).contiguous().view(-1, 64)

    emp = torch.empty(0, dtype=torch.bfloat16, device=dev)
    nol = torch.empty(0, dtype=torch.int64, device=dev)

    def runner(kind, c, tl=None):
        tl = nol if tl is None else tl
        if kind == "rtz":
            return lambda x, out: ext.rtz_run(pk("rtz", pack_rtz), x, out, *sync(("rtz",) + c), tl, *c)
        if kind == "rtc2":
            return lambda x, out: ext.rtc2_run(pk("e0", pack64), x, out, *c)
        if kind == "rtw":
            return lambda x, out: ext.rtw_run(hi, lo, x, out, *sync(("rtw",) + c), *c)
        if kind == "rtwp":
            return lambda x, out: ext.rtw_run(pk(("nc", c[1]), lambda: pack_nc(c[1])), emp, x, out, *sync(("rtwp",) + c), *c)
        if kind == "rtws":
            return lambda x, out: ext.rtws_run(pk(("nc", c[1]), lambda: pack_nc(c[1])), emp, x, out, *sync(("rtws",) + c), *c)
        raise ValueError(kind)

    def nm_of(kind, c):
        return f"{kind}{c}".replace(" ", "")

    # --- ingress micro-benchmarks (128 CTAs, 128 KB per CTA, all copies issued at t = 0; done = median / max over CTAs)
    try:
        src = torch.randint(0, 255, (96 << 20,), dtype=torch.uint8, device=dev)
        sink = torch.zeros(4, dtype=torch.int32, device=dev)
        tlm = torch.zeros(4 * 1024, dtype=torch.int64, device=dev)
        K = 128 * 1024
        mbs = []
        for sh in (1, 4, 8):
            mbs += [(f"cp.async SH{sh} plain", lambda sh=sh: ext.cpa_run(src, 128, K, K, sh, tlm, sink, 256)),
                    (f"TMA-bulk SH{sh} plain", lambda sh=sh: ext.ing_run(src, 128, K, 8, 16384, sh, -1, tlm, sink, 1)),
                    (f"LDG SH{sh} plain", lambda sh=sh: ext.ldg_run(src, 128, K, 32, sh, tlm, sink, 256))]
        mbs += [("cp.async SH8 cluster-attr1", lambda: ext.cpa_run(src, 128, K, K, 8, tlm, sink, 256 + 1024)),
                ("cp.async SH8 cluster2", lambda: ext.cpa_run(src, 128, K, K, 8, tlm, sink, 256 + 2048)),
                ("TMA-bulk SH8 cluster-attr1", lambda: ext.ing_run(src, 128, K, 8, 16384, 8, 0, tlm, sink, 1)),
                ("TMA-bulk SH4 multicast2", lambda: ext.ing_run(src, 128, K, 8, 16384, 4, 1, tlm, sink, 1)),
                ("cp.async SH8 128thr", lambda: ext.cpa_run(src, 128, K, K, 8, tlm, sink, 128)),
                ("cp.async SH8 512thr", lambda: ext.cpa_run(src, 128, K, K, 8, tlm, sink, 512))]
        line = []
        for nm, fn in mbs:
            v = tline(fn, tlm, 128, 4, reps=5)
            line.append(f"{nm} {float(v[:, 2].median()):.2f}/{float(v[:, 2].max()):.2f}")
        _p("[RZ] ingress 128KB/CTA cold done med/max us: " + " | ".join(line))
        outr = torch.zeros(4 << 20, dtype=torch.float32, device=dev)
        reds = [(f"red {p * 4 // 1024}KB/CTA S16 v4", lambda p=p: ext.red_run(outr, 128, p, 16, 0, 0, tlm)) for p in (2048, 4096, 8192)]
        gs = [_graph(fn) for _, fn in reds] + [gfix]
        tg(gs, 3)
        res = [tg(gs, 15) for _ in range(3)]
        _p("[RZ] red.add tails (graph t us): " + " | ".join(f"{nm} {statistics.median(r[i] - r[-1] for r in res):.2f}" for i, (nm, _) in enumerate(reds)))
        del src, outr, gs
    except Exception as e:
        _p(f"[RZ] micro-benchmarks failed: {str(e)[:200]}")

    good = {}
    for m in (128, 256):
        if time.time() - t_start > 230:
            _p(f"[RZ] m={m} skipped (time)")
            continue
        named, keep = [], []
        cands = [(k, c) for k, c in BASE[m]] + [("rtz", c) for c in RTZ[m]]
        for kind, c in cands:
            nm = nm_of(kind, c)
            abl = kind == "rtz" and c[6] != 0
            try:
                fn = runner(kind, c)
                if abl:
                    xx = _inputs(m, 3, False, dev); oo = torch.empty((m, 256), device=dev); fn(xx, oo); fn(xx, oo); torch.cuda.synchronize()
                    ok, msg = True, "ablation"
                else:
                    ok, msg = _check(fn, m, w, hi, lo, dev)
            except Exception as e:
                ok, msg = False, str(e)[:120]
            if not ok:
                _p(f"[RZ] m={m} {nm} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev)
            out = torch.empty((m, 256), device=dev)
            keep += [x, out]
            named.append((nm + (" ABL" if abl else ""), _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        gs = [g for _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(RR)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm))
        _p(f"[RZ] == m={m} (gfix {tf:.2f}; t = graph - gfix, median of {RR} rounds x {RN} [min..max])")
        for t, a, b, nm in sorted(rows):
            _p(f"[RZ] m={m} {t:5.2f} [{a:5.2f}..{b:5.2f}] {nm}")
        good[m] = [nm for t, a, b, nm in sorted(rows) if not nm.endswith("ABL")]
        del named, gs
        for c in TLC[m]:
            if time.time() - t_start > 250:
                break
            try:
                TT = (m + 127) // 128
                G = TT * (8 // c[0]) * (128 // c[1])
                tl = torch.zeros(G * 16, dtype=torch.int64, device=dev)
                x = _inputs(m, 3, False, dev)
                out = torch.empty((m, 256), device=dev)
                f = runner("rtz", c, tl)
                v = tline(lambda: f(x, out), tl, G, 16)
                names = ["start", "issued", "kb0", "loop", "rdy", "end", "epoch"]
                _p(f"[RZ] TL m={m} {nm_of('rtz', c)}: " + " ".join(f"{names[i]} {float(v[:, i].median()):.2f}/{float(v[:, i].max()):.2f}" for i in range(7))
                   + " | kb " + " ".join(f"{float(v[:, 8 + j].median()):.2f}" for j in range(8)))
            except Exception as e:
                _p(f"[RZ] TL m={m} failed: {str(e)[:100]}")
    # off-bucket m: exactness of the bucket's main rtz configs at m, timed next to the bucket's baselines
    for m, b in NEAR:
        if time.time() - t_start > 262:
            _p(f"[RZ] near m={m} skipped (time)")
            continue
        named, keep = [], []
        for kind, c in [(k, c) for k, c in BASE[b]] + [("rtz", c) for c in NEAR_RTZ[b]]:
            nm = nm_of(kind, c)
            try:
                fn = runner(kind, c)
                ok, msg = _check(fn, m, w, hi, lo, dev, reps=1)
            except Exception as e:
                ok, msg = False, str(e)[:120]
            if not ok:
                _p(f"[RZ] near m={m} {nm} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev)
            out = torch.empty((m, 256), device=dev)
            keep += [x, out]
            named.append((nm, _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        if not named:
            continue
        gs = [g for _, g in named] + [gfix]
        tg(gs, 3)
        res = [tg(gs, RN) for _ in range(min(RR, 3))]
        rows = sorted((statistics.median(r[i] - r[-1] for r in res), nm) for i, (nm, _) in enumerate(named))
        _p(f"[RZ] near m={m} (bucket {b}; all exact unless FAIL above): " + " | ".join(f"{nm} {t:.2f}" for t, nm in rows))
        del named, gs
    _p(f"[RZ] done {time.time() - t_start:.0f}s")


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
        _p(f"[RZ] probe failed: {str(e)[:300]}")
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

if __name__ == '__main__':
    src = (TEMPLATE.replace('@@CU@@', cuda_source()).replace('@@CPP@@', CPP).replace('@@FUNCS@@', repr(FUNCS))
           .replace('@@RTZ@@', repr(RTZ)).replace('@@BASE@@', repr(BASE)).replace('@@TL@@', repr(TL))
           .replace('@@NEAR@@', repr(NEAR)).replace('@@NEAR_RTZ@@', repr(NEAR_RTZ)))
    out = HERE + '/probe_rtz.py'
    open(out, 'w').write(src)
    print('wrote', out, len(src))
