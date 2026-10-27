# agent_router3: generate the H200 check-run probe (scratch/agent_router3/probe_rtx.py).
# kernel_fn is plain torch (passes the 9 tests); prepare() builds the router kernels (current picks rtc2 / rtw / rtws +
# src/rtx.cu rtx), checks every exact candidate (FP64 reference, all rows, probe rows, bitwise one-hot rows),
# times them judge-style (CUDA graph of one launch, cold L2, alternating order, minus a trivial-kernel graph, 9 rounds
# x 41), prints per-CTA timelines for a few configs, times off-bucket m with the bucket's kernels, and re-prints all
# result lines at exit (the log keeps only the last 16 KB).
# usage: python3 scratch/agent_router3/gen_probe3.py   (then validate locally with flock + tlrun, see README notes)
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# (kind, cfg): rtc2 (NT, CS, STG, PROMO) | rtw / rtwp / rtws (MT, NC, KSPL, STG) | rtx (NT, ES, KBC, STG, PROMO, ABL)
# rtx ABL != 0 = diagnostic ablations (timed, not checked): 1 no wgmma, 2 no epilogue, 3 loads only
CANDS = {
    128: [("rtc2", (64, 8, 8, 64)), ("rtc2", (64, 8, 8, 128)), ("rtws", (128, 16, 8, 6)),
          ("rtx", (128, 1, 8, 4, 128, 0)), ("rtx", (128, 1, 8, 3, 128, 0)), ("rtx", (128, 1, 8, 5, 128, 0)),
          ("rtx", (128, 1, 8, 6, 128, 0)), ("rtx", (128, 1, 8, 8, 128, 0)), ("rtx", (128, 1, 8, 4, 256, 0)),
          ("rtx", (128, 1, 8, 4, 64, 0)), ("rtx", (128, 0, 4, 3, 128, 0)), ("rtx", (128, 0, 4, 4, 128, 0)),
          ("rtx", (64, 1, 16, 8, 128, 0)), ("rtx", (64, 1, 16, 6, 128, 0)), ("rtx", (128, 1, 16, 6, 128, 0)),
          ("rtx", (128, 1, 8, 4, 128, 3)), ("rtx", (128, 1, 8, 4, 128, 2)), ("rtx", (128, 1, 8, 4, 128, 1)),
          ("rtx", (128, 1, 8, 8, 128, 3)), ("rtx", (128, 0, 4, 3, 128, 3))],
    256: [("rtw", (128, 32, 8, 6)), ("rtws", (64, 32, 4, 8)), ("rtwp", (128, 32, 8, 6)),
          ("rtx", (256, 1, 8, 4, 128, 0)), ("rtx", (256, 1, 8, 3, 128, 0)), ("rtx", (256, 1, 8, 5, 128, 0)),
          ("rtx", (256, 1, 8, 4, 256, 0)), ("rtx", (128, 0, 8, 4, 128, 0)), ("rtx", (128, 0, 8, 5, 128, 0)),
          ("rtx", (128, 0, 8, 6, 128, 0)), ("rtx", (128, 1, 16, 6, 128, 0)), ("rtx", (128, 1, 16, 8, 128, 0)),
          ("rtx", (128, 1, 16, 4, 128, 0)), ("rtx", (256, 0, 4, 4, 128, 0)),
          ("rtx", (256, 1, 8, 4, 128, 3)), ("rtx", (256, 1, 8, 4, 128, 2)), ("rtx", (256, 1, 8, 4, 128, 1)),
          ("rtx", (128, 0, 8, 5, 128, 3)), ("rtx", (128, 1, 16, 6, 128, 3)), ("rtx", (128, 0, 8, 5, 128, 2))],
}
# per-CTA globaltimer timelines (median / max over CTAs of each stamp, median over 9 replays)
TL = {128: [("rtx", (128, 1, 8, 4, 128, 0)), ("rtx", (128, 0, 4, 3, 128, 0)), ("rtx", (128, 1, 8, 8, 128, 0))],
      256: [("rtx", (256, 1, 8, 4, 128, 0)), ("rtx", (128, 0, 8, 5, 128, 0)), ("rtx", (128, 1, 16, 6, 128, 0))]}
# off-bucket m: (m, bucket): every exact candidate of the bucket is checked at m (judge checker) and the best 6 timed
NEAR = [(33, 128), (100, 128), (129, 256), (200, 256)]


def cuda_source():
    rtx = sorted({c[:4] for m in CANDS for k, c in CANDS[m] if k == "rtx"})
    defs = '#define RTX_LIST ' + ' '.join('RTXL(' + ', '.join(str(v) for v in c) + ')' for c in rtx) + '\n'
    rtc2 = open(ROOT + '/src/rtc2.cu').read()
    full = "RTC2L(64, 8, 8) RTC2L(64, 8, 6) RTC2L(64, 16, 8) RTC2L(64, 4, 8) RTC2L(32, 16, 4) RTC2L(32, 16, 8) RTC2L(32, 8, 8)"
    assert full in rtc2
    rtc2 = rtc2.replace(full, "RTC2L(64, 8, 8)").replace("  RTC2L(16, 16, 4) RTC2L(16, 8, 8)\n", "")
    rtw = open(ROOT + '/src/rtw.cu').read()
    full = ("RTWL(64, 64, 4) RTWL(64, 64, 8) RTWL(128, 64, 4) RTWL(64, 128, 4) RTWL(128, 128, 3) RTWL(64, 32, 8) RTWL(128, 32, 6)\n"
            "  RTWL(256, 32, 4) RTWL(256, 32, 5) RTWL(128, 32, 8) RTWL(192, 32, 5) RTWL(128, 48, 6)")
    assert full in rtw
    rtw = rtw.replace(full, "RTWL(128, 32, 6)")
    srcs = [rtc2, rtw, '#undef RTWL\n', open(ROOT + '/src/rtws.cu').read(), '#undef RTWL\n', open(ROOT + '/src/rtx.cu').read()]
    s = defs + '\n'.join(srcs)
    return s.replace('#include <torch/extension.h>\n', '').replace('#include <ATen/cuda/CUDAContext.h>\n', '')


CPP = """
void rtc2_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t CS, int64_t STG, int64_t PROMO);
void rtw_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void rtws_run(torch::Tensor hi, torch::Tensor lo, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, int64_t MT, int64_t NC, int64_t KSPL, int64_t STG);
void rtx_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl, int64_t NT, int64_t ES, int64_t KBC, int64_t STG, int64_t PROMO, int64_t ABL);
"""

TEMPLATE = r'''# okc: problem=muse_bf16_proj
"""probe_rtx (agent_router3): router m = 128 / 256 kernels (current picks rtc2 / rtw / rtws vs src/rtx.cu rtx)
timed on the judge GPU. kernel_fn is plain torch; everything else happens in prepare()."""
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
CANDS = @@CANDS@@
TLC = @@TL@@
NEAR = @@NEAR@@

_OUT = []
atexit.register(lambda: print("\n".join(["[RX-END]"] + _OUT), flush=True))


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
    """FP64 rel L2 < 2e-5 (normal and outlier inputs, each twice: the epoch protocol), every row < 1e-4 (judge row
    rule with the 0.1 floor), probe rows < 1e-3, and all-one-hot inputs bitwise equal to fp32 2^p (hi + lo)."""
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
    ext = load_inline("rtx_probe_v1", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["rtc2_run", "rtw_run", "rtws_run", "rtx_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    _p(f"[RX] {torch.cuda.get_device_name(dev)} compiled {time.time() - t0:.0f}s")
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
    PK, SY = {}, {}

    def pk(key, f):
        if key not in PK:
            PK[key] = f()
        return PK[key]

    def sync(key):
        if key not in SY:
            SY[key] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
        return SY[key]

    def pack_e(es):
        if es:   # [8][128 kb][4 groups][hi 8 | lo 8][64]
            return torch.stack([hi.view(8, 4, 8, 128, 64).permute(0, 3, 1, 2, 4), lo.view(8, 4, 8, 128, 64).permute(0, 3, 1, 2, 4)],
                               dim=3).contiguous().view(-1, 64)
        return torch.stack([hi.view(4, 64, 128, 64).permute(0, 2, 1, 3), lo.view(4, 64, 128, 64).permute(0, 2, 1, 3)],
                           dim=2).contiguous().view(-1, 64)

    def pack_nc(nc):
        return torch.stack([hi.view(256 // nc, nc, 128, 64).permute(0, 2, 1, 3), lo.view(256 // nc, nc, 128, 64).permute(0, 2, 1, 3)],
                           dim=2).contiguous().view(-1, 64)

    emp = torch.empty(0, dtype=torch.bfloat16, device=dev)
    nol = torch.empty(0, dtype=torch.int64, device=dev)

    def runner(kind, c, tl=None):
        tl = nol if tl is None else tl
        if kind == "rtc2":
            return lambda x, out: ext.rtc2_run(pk("e0", lambda: pack_e(0)), x, out, *c)
        if kind == "rtw":
            return lambda x, out: ext.rtw_run(hi, lo, x, out, *sync(("rtw",) + c), *c)
        if kind == "rtwp":
            return lambda x, out: ext.rtw_run(pk(("nc", c[1]), lambda: pack_nc(c[1])), emp, x, out, *sync(("rtwp",) + c), *c)
        if kind == "rtws":
            return lambda x, out: ext.rtws_run(pk(("nc", c[1]), lambda: pack_nc(c[1])), emp, x, out, *sync(("rtws",) + c), *c)
        if kind == "rtx":
            return lambda x, out: ext.rtx_run(pk(("e", c[1]), lambda: pack_e(c[1])), x, out, *sync(("rtx",) + c), tl, *c)
        raise ValueError(kind)

    isabl = lambda kind, c: kind == "rtx" and c[5] != 0
    good = {}
    RR, RN = (1, 3) if os.environ.get("PROBE_FAST") else (9, 41)   # rounds x reps (PROBE_FAST: local smoke test only)
    for m in (128, 256):
        if time.time() - t_start > 240:
            _p(f"[RX] m={m} skipped (time)")
            continue
        named, keep = [], []
        for kind, c in CANDS[m]:
            nm = f"{kind}{c}"
            try:
                fn = runner(kind, c)
                if isabl(kind, c):
                    xx = _inputs(m, 3, False, dev); oo = torch.empty((m, 256), device=dev); fn(xx, oo); torch.cuda.synchronize()
                    ok, msg = True, "ablation"
                else:
                    ok, msg = _check(fn, m, w, hi, lo, dev)
            except Exception as e:
                ok, msg = False, str(e)[:120]
            if not ok:
                _p(f"[RX] m={m} {nm} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev)
            out = torch.empty((m, 256), device=dev)
            keep += [x, out]
            named.append((nm + (" ABL" if isabl(kind, c) else ""), _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        gs = [g for _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(RR)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm))
        _p(f"[RX] == m={m} (gfix {tf:.2f}; t = graph - gfix, median of {RR} rounds x {RN} [min..max])")
        for t, a, b, nm in sorted(rows):
            _p(f"[RX] m={m} {t:5.2f} [{a:5.2f}..{b:5.2f}] {nm}")
        good[m] = [nm for t, a, b, nm in sorted(rows) if not nm.endswith("ABL")]
        del named, gs
        # timelines
        for kind, c in TLC[m]:
            if time.time() - t_start > 255:
                break
            try:
                nt = c[0]
                G = ((m + nt - 1) // nt) * (256 // (32 if c[1] else 64)) * (128 // c[2])
                tl = torch.zeros(G * 8, dtype=torch.int64, device=dev)
                x = _inputs(m, 3, False, dev)
                out = torch.empty((m, 256), device=dev)
                f = runner(kind, c, tl)
                g = _graph(lambda: f(x, out))
                vals = []
                for _ in range(9):
                    FL.sum(); g.replay(); torch.cuda.synchronize()
                    a_ = tl.view(G, 8).double()
                    vals.append((a_ - a_[:, 0].min()) / 1e3)
                v = torch.stack(vals).median(dim=0).values
                names = ["start", "first", "last", "loop", "staged", "epoch", "reduced"]
                _p(f"[RX] TL m={m} {kind}{c}: " + " ".join(f"{names[i]} {float(v[:, i].median()):.2f}/{float(v[:, i].max()):.2f}" for i in range(7)))
                del g
            except Exception as e:
                _p(f"[RX] TL m={m} {kind}{c} failed: {str(e)[:100]}")
    # off-bucket m: judge-style check of every exact candidate of the bucket at m, time the bucket's best 6 there
    for m, b in NEAR:
        if time.time() - t_start > 262:
            _p(f"[RX] near m={m} skipped (time)")
            continue
        named, keep = [], []
        for kind, c in CANDS[b]:
            if isabl(kind, c):
                continue
            nm = f"{kind}{c}"
            try:
                fn = runner(kind, c)
                ok, msg = _check(fn, m, w, hi, lo, dev, reps=1)
            except Exception as e:
                ok, msg = False, str(e)[:120]
            if not ok:
                _p(f"[RX] near m={m} {nm} FAIL {msg}")
                continue
            if nm in good.get(b, [])[:6]:
                x = _inputs(m, 3, False, dev)
                out = torch.empty((m, 256), device=dev)
                keep += [x, out]
                named.append((nm, _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        if not named:
            continue
        gs = [g for _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(min(RR, 5))]
        rows = sorted((statistics.median(r[i] - r[-1] for r in res), nm) for i, (nm, _) in enumerate(named))
        _p(f"[RX] near m={m} (bucket {b}, all exact candidates pass unless listed): " + " | ".join(f"{nm} {t:.2f}" for t, nm in rows))
        del named, gs
    _p(f"[RX] done {time.time() - t_start:.0f}s")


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
        _p(f"[RX] probe failed: {str(e)[:300]}")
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
    src = (TEMPLATE.replace('@@CU@@', cuda_source()).replace('@@CPP@@', CPP).replace('@@CANDS@@', repr(CANDS))
           .replace('@@TL@@', repr(TL)).replace('@@NEAR@@', repr(NEAR)))
    out = HERE + '/probe_rtx.py'
    open(out, 'w').write(src)
    print('wrote', out, len(src))
