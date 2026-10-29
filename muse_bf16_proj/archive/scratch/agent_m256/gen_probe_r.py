# agent_m256: generate the H200 check-run probe scratch/agent_m256/probe_r.py (router m=128 / m=256: rtzy = rtz +
# dedicated zeroing CTAs (OPT 512) / staged first issue (OPT 1024)). kernel_fn is plain torch (passes the 9 tests);
# prepare() builds src/rtzy.cu, checks every exact config (FP64 rel L2 < 2e-5, judge-style row / probe-row checks,
# bitwise one-hot rows, every case run twice: the epoch protocol), times them judge-style (CUDA graph of one launch,
# 256 MB L2 flush before each replay, alternating order, minus a trivial-kernel graph), prints per-CTA timelines
# (incl. when the zeroing CTAs publish) and off-bucket m, and re-prints the result lines at exit.
# usage: python3 scratch/agent_m256/gen_probe_r.py   -> scratch/agent_m256/probe_r.py
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# rtzy (RW, KBC, STG, NH, LDR, CL, ABL, OPT); OPT 128 tile-fastest order, 1 RS, 512 zeroing CTAs, 1024 staged issue
A = (1, 8, 8, 1, 3, 1, 0, 128)          # = v102's rtz pick at m = 128
B = (2, 8, 7, 2, 3, 1, 0, 129)          # = v102's rtz pick at m = 256
CANDS = {128: [A, A[:7] + (128 | 512,), A[:7] + (128 | 1024,), A[:7] + (128 | 1536,), (1, 8, 8, 1, 3, 1, 0, 129),
               (1, 8, 8, 1, 3, 1, 0, 129 | 512)],
         256: [B, B[:7] + (129 | 512,), B[:7] + (129 | 1024,), B[:7] + (129 | 1536,), (2, 8, 6, 2, 3, 1, 0, 128),
               (2, 8, 6, 2, 3, 1, 0, 128 | 1024)]}
TL = {128: [A, A[:7] + (640,), A[:7] + (1152,), A[:7] + (1664,)], 256: [B, B[:7] + (641,), B[:7] + (1153,), B[:7] + (1665,)]}
NEAR = [(100, 128, [A, A[:7] + (640,), A[:7] + (1664,)]), (200, 256, [B, B[:7] + (641,), B[:7] + (1153,)])]


def cuda_source():
    keys = []
    for m in CANDS:
        for c in CANDS[m] + TL[m]:
            k = c[:7] + (c[7] & ~64,)
            if k not in keys:
                keys.append(k)
    return ('#define RTZY_LIST ' + ' '.join('RTZYL(' + ', '.join(str(v) for v in k) + ')' for k in keys) + '\n' +
            open(ROOT + '/src/rtzy.cu').read())


CPP = ("void rtzy_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, "
       "torch::Tensor tl, int64_t RW, int64_t KBC, int64_t STG, int64_t NH, int64_t LDR, int64_t CL, int64_t ABL, int64_t OPT);\n")

TEMPLATE = r'''# okc: problem=muse_bf16_proj
"""probe_r (agent_m256): router m=128 / m=256 with rtzy (rtz + dedicated zeroing CTAs on the idle SMs / staged first
issue) vs the rtz configs v102 ships, timed on the judge GPU. kernel_fn is plain torch; everything else happens in
prepare()."""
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


HDR = r"""#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }
"""
CUDA = HDR + r"""@@CUDA@@"""
CPP = r"""@@CPP@@"""
CANDS = @@CANDS@@
TLC = @@TL@@
NEAR = @@NEAR@@

_OUT = []
atexit.register(lambda: print("\n".join(["[PR-END]"] + _OUT), flush=True))


def _p(line, keep=True):
    if keep:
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


def _inputs(m, seed, outliers, dev, K=8192):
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


def _check(fn, w, hi, lo, m, dev):
    """FP64 rel L2 < 2e-5 (judge 1e-4), rows <= 5e-4 with the 0.1 floor, probe rows <= 1e-3, normal + outliers, each run
    twice (epoch protocol); bitwise one-hot rows (= fp32 2^p (hi + lo))."""
    worst = 0.0
    for sd, outl in ((7, False), (11, True)):
        x = _inputs(m, sd, outl, dev)
        ref = x.double() @ w.double().t()
        for _ in range(2):
            out = torch.full((m, 256), float("nan"), device=dev)
            fn(x, out); torch.cuda.synchronize()
            o = out.double()
            if not bool(torch.isfinite(o).all()):
                return False, "NaN/Inf"
            err = float((o - ref).norm() / ref.norm())
            rows = (o - ref).norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
            pr = ((x != 0).sum(-1) == 1).nonzero().flatten()
            pe = float(((o[pr] - ref[pr]).norm(dim=1) / ref[pr].norm(dim=1)).max()) if len(pr) else 0.0
            worst = max(worst, err)
            if not (err < 2e-5 and float(rows.max()) <= 5e-4 and pe <= 1e-3):
                return False, f"err {err:.2e} row {float(rows.max()):.2e} probe {pe:.2e}"
    g = torch.Generator(device=dev).manual_seed(9)
    cols = torch.randint(8192, (m,), generator=g, device=dev)
    pw = torch.randint(3, 8, (m,), generator=g, device=dev)
    sg = torch.randint(2, (m,), generator=g, device=dev) * 2 - 1
    vals = (sg * 2.0 ** pw).float()
    xo = torch.zeros((m, 8192), device=dev)
    xo[torch.arange(m, device=dev), cols] = vals
    xo = xo.to(torch.bfloat16)
    out = torch.full((m, 256), float("nan"), device=dev)
    fn(xo, out); torch.cuda.synchronize()
    exp = vals[:, None] * (hi.float() + lo.float())[:, cols].t()
    if not bool(torch.equal(out, exp)):
        return False, f"one-hot rows not exact ({int((out != exp).sum())} mismatches)"
    return True, f"exact (err {worst:.1e}, one-hot bitwise)"


def _pack_rtz(hi, lo):
    H = hi.view(8, 4, 8, 128, 64)
    L = lo.view(8, 4, 8, 128, 64)
    P = torch.stack([H, L], dim=2)
    return P.permute(0, 4, 1, 2, 3, 5).contiguous().view(-1)


def _probe(weights, t_start):
    dev = weights["router"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("rtzy_probe_r_v1", cpp_sources=CPP, cuda_sources=CUDA, functions=["rtzy_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    _p(f"[PR] {torch.cuda.get_device_name(dev)} compiled rtzy {time.time() - t0:.0f}s")
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)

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

    z = torch.zeros(1, device=dev)
    gfix = _graph(lambda: z.add_(1))
    nol = torch.zeros(0, dtype=torch.int64, device=dev)
    RR, RN = (1, 3) if os.environ.get("PROBE_FAST") else (7, 31)
    w = weights["router"].contiguous()
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    wp = _pack_rtz(hi, lo)
    keep = []
    SYNC = {}

    def runner(c, tl=nol):
        if c not in SYNC:
            SYNC[c] = (torch.zeros(4096, dtype=torch.int32, device=dev), torch.zeros(1024, dtype=torch.int32, device=dev))
        tk, rd = SYNC[c]
        return lambda x, out: ext.rtzy_run(wp, x, out, tk, rd, tl, *c)

    for m in CANDS:
        named = []
        for c in CANDS[m]:
            fn = runner(c)
            try:
                ok, msg = _check(fn, w, hi, lo, m, dev)
            except Exception as ex:
                ok, msg = False, str(ex)[:150]
            if not ok:
                _p(f"[PR] m={m} rtzy{c} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev)
            out = torch.empty((m, 256), device=dev)
            keep.extend([x, out])
            named.append((f"rtzy{c}", msg, _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        gs = [g for _, _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(RR)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, msg, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm, msg))
        _p(f"[PR] == router m={m} (gfix {tf:.2f}; t = graph - gfix, median of {RR} rounds x {RN} reps [min..max])")
        for t, a, b, nm, msg in sorted(rows):
            _p(f"[PR] {t:6.2f} [{a:6.2f}..{b:6.2f}] {nm}  {msg}")
        del named, gs
    # timelines: per-CTA stamps (globaltimer, us from the earliest start; median CTA / max over CTAs, median of 9 replays)
    for m in TLC:
        for c in TLC[m]:
            try:
                TT = (m + 127) // 128
                nz = 4 if c[7] & 512 else 0
                G = TT * (8 // c[0]) * (128 // c[1]) + nz
                tl = torch.zeros(G * 16, dtype=torch.int64, device=dev)
                f = runner(c, tl)
                x = _inputs(m, 3, False, dev)
                out = torch.empty((m, 256), device=dev)
                g = _graph(lambda: f(x, out))
                vals = []
                for _ in range(9):
                    tl.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
                    a_ = tl.view(G, 16).double()
                    t0_ = a_[:, 0].min()
                    vals.append((a_ - t0_) / 1e3)
                v = torch.stack(vals).median(dim=0).values
                vz, vw = v[:nz], v[nz:]
                names = ["start", "issued", "kb0", "loop", "rdy", "end", "epoch"]
                line = f"[PR] TL m={m} rtzy{c}: " + " ".join(f"{names[i]} {float(vw[:, i].median()):.2f}/{float(vw[:, i].max()):.2f}" for i in range(7))
                if nz:
                    line += f" | zero-CTAs publish {float(vz[:, 6].median()):.2f}/{float(vz[:, 6].max()):.2f}"
                line += " | kb " + " ".join(f"{float(vw[:, 8 + j].median()):.2f}" for j in range(8))
                _p(line)
                del g
            except Exception as ex:
                _p(f"[PR] TL m={m} rtzy{c} failed: {str(ex)[:120]}")
    for m, b, cfgs in NEAR:
        if time.time() - t_start > 300:
            break
        nn = []
        for c in cfgs:
            fn = runner(c)
            try:
                ok, msg = _check(fn, w, hi, lo, m, dev)
            except Exception as ex:
                ok, msg = False, str(ex)[:100]
            if not ok:
                _p(f"[PR] near m={m} rtzy{c} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev)
            out = torch.empty((m, 256), device=dev)
            keep.extend([x, out])
            nn.append((f"rtzy{c}", _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        if not nn:
            continue
        gs = [g for _, g in nn] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(3)]
        _p(f"[PR] near m={m} (bucket {b}; exact unless FAIL listed): " +
           " | ".join(f"{nm} {statistics.median(r[i] - r[-1] for r in res):.2f}" for i, (nm, _) in enumerate(nn)))
        del nn, gs
    _p(f"[PR] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    st["choice"] = "probe_r: plain torch kernel_fn"
    try:
        _probe(weights, t_start)
    except Exception as e:
        _p(f"[PR] probe failed: {str(e)[:300]}")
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
    out = sys.argv[1] if len(sys.argv) > 1 else HERE + '/probe_r.py'
    src = (TEMPLATE.replace('@@CUDA@@', cuda_source()).replace('@@CPP@@', CPP).replace('@@CANDS@@', repr(CANDS))
           .replace('@@TL@@', repr(TL)).replace('@@NEAR@@', repr(NEAR)))
    open(out, 'w').write(src)
    print('wrote', out, len(src))
