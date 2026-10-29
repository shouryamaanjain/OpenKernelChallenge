# agent_m128b: generate the H200 check-run probe scratch/agent_m128b/probe_m128b.py.
# kernel_fn is plain torch (passes the 9 tests); prepare() builds src/wqx_body.cu (wqx) + src/lts.cu (pinned cuBLASLt),
# checks every exact wqx config (bitwise probe rows at the escape columns vs the bf16-rounded FP64 reference, judge-like
# rel L2 / per-row check, 3 replays), times everything judge-style (CUDA graph of one launch, cold L2: a 256 MB read
# before every replay, alternating order, RR rounds x RN reps, minus a trivial-kernel graph), prints per-CTA timelines of
# the main configs, checks off-bucket m, and re-prints all result lines at exit (the log keeps only the last 16 KB).
# usage: python3 scratch/agent_m128b/gen_probe.py   -> scratch/agent_m128b/probe_m128b.py
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# wqx cfg: (WS, XS, S, ABL). Exact options: 131072 ST (stmatrix BF16 tile in an old W slot), 262144 CH2 (2 k-blocks per
# x / W ring slot: WS / XS count 2-k-block slots, 24 KB W copies), 134217728 LF (raw W double-buffered, its LDS issued
# with the wgmma issue instead of right before the next wgmma.fence), 8388608 STAG (W chunk 0 first, the rest of the
# initial ring after it lands), 536870912 XM (x tiles as 32-token sub-boxes from 3 issuing warps).
# Diagnostics (timed only): +10 compute-only, +5 memory-only, +7 W only, +13 x only, +16 no K-split reduction (with ST:
# no receive buffer, so bigger rings fit), +266 compute-only without escape patch, +298 NOWAIT (no barriers / data /
# patch); 1048576 WATCH (exact; chunk arrival stamps, timeline only).
E2 = 131072 | 262144                 # CH2 + ST
E2L = E2 | 134217728                 # CH2 + ST + LF (main line)
E1 = 131072                          # CH1 + ST
X = 4096                             # XPF: every CTA prefetches its x token rows into L2 before its W burst
CANDS = [("wqx", (4, 3, 2, E2L)), ("wqx", (4, 3, 2, E2L | X)), ("wqx", (3, 3, 2, E2L | X)), ("wqx", (4, 3, 2, E2L | X | 8388608)),
         ("wqx", (5, 8, 2, E1 | X)), ("wqx", (5, 8, 2, E1)),
         ("wqx", (4, 3, 2, E2L | X | 10)), ("wqx", (4, 3, 2, E2L | X | 5)), ("wqx", (4, 3, 2, E2L | X | 7)),
         ("wqx", (4, 3, 2, E2L | X | 13)), ("wqx", (4, 3, 2, E2L | X | 16)), ("wqx", (4, 3, 2, E2L | 13)),
         ("lt", (3, (66, 18, 1, 0, 0, 4, 35, 0, 5))), ("mm", ())]
DIAG = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 256 | 16384 | 32768
TL = [(4, 3, 2, E2L), (4, 3, 2, E2L | X), (4, 3, 2, E2L | 1048576), (4, 3, 2, E2L | X | 1048576), (3, 3, 2, E2L | X | 1048576)]
NEAR_M = [100]


def strip_torch(s):
    return s.replace('#include <torch/extension.h>\n', '').replace('#include <ATen/cuda/CUDAContext.h>\n', '')


def wqx_source():
    cfgs = sorted({c for k, c in CANDS if k == "wqx"} | set(TL))
    lst = "#define WQX_LIST(X) " + " ".join(f"X({a}, {b}, {c}, {d})" for a, b, c, d in cfgs) + "\n"
    return lst + strip_torch(open(HERE + '/wqx_body_probe3.cu').read())


def lts_source():
    return strip_torch(open(ROOT + '/src/lts.cu').read())


CPP_WQX = ("void wqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, "
           "int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg, torch::Tensor sync);\n")
CPP_LTS = "int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);\n"


def host_helpers():
    src = open(ROOT + '/sub_v91.py').read()
    out = []
    for name in ("_d9", "_knat", "compress_nat", "wg_units"):
        m = re.search(r"^def " + re.escape(name) + r"\(.*?(?=^def |^[A-Z_]+ = |^# ----)", src, re.S | re.M)
        assert m, name
        out.append(m.group(0).rstrip() + "\n")
    wh = open(ROOT + '/scratch/agent_m128/wqg_host.py').read()
    a = wh.index("def wqg_starts")
    b = wh.index("def _nat_lane_elem")
    xh = open(HERE + '/wqx_host.py').read()
    xh = xh[xh.index("def _nat_lane_elem"):]
    return "_KNAT = None\n\n\n" + "\n\n".join(out) + "\n\n" + wh[a:b] + "\n\n" + xh


TEMPLATE = r'''# okc: problem=muse_bf16_proj
"""probe_m128b (agent_m128b): unpooler m=128 with wqx (src/wqx_body.cu: 128-row CTAs, 2 consumer warpgroups x 64 rows,
register-decoded 12-bit weights as the wgmma A operand, double-buffered A, K split over cluster pairs with a token-half
st.async exchange) vs the pinned cuBLASLt config and torch.mm, timed on the judge GPU. kernel_fn is plain torch;
everything else happens in prepare()."""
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


PRE = r"""#include <c10/cuda/CUDAStream.h>
namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }
"""
CUDA_WQX = PRE + r"""@@WQX@@"""
CUDA_LTS = PRE + r"""@@LTS@@"""
CPP_WQX = r"""@@CPPWQX@@"""
CPP_LTS = r"""@@CPPLTS@@"""
CANDS = @@CANDS@@
DIAG = @@DIAG@@
TLC = @@TL@@
NEAR_M = @@NEAR@@
E2L = @@E2L@@

_OUT = []
atexit.register(lambda: print("\n".join(["[MB-END]"] + _OUT), flush=True))


def _p(line):
    _OUT.append(line)
    print(line, flush=True)


@@HOST@@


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


def _inputs(m, seed, outliers, dev, K):
    """reference.generate_input's distribution (normal / 1% channels x30, ~1/8 one-hot power-of-two probe rows)."""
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


def _probe_x(w, m):
    """one-hot rows at the columns of the smallest |w| (where the 12-bit escapes live) and random columns."""
    K = w.shape[1]
    cols = (torch.argsort(w.float().abs().flatten())[:4 * m] % K).tolist()
    g = torch.Generator(device=w.device).manual_seed(7)
    x = torch.zeros((m, K), device=w.device)
    for i in range(m):
        c = cols[i] if i % 2 == 0 else int(torch.randint(K, (1,), generator=g, device=w.device))
        x[i, c] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    return x.to(torch.bfloat16)


def _check(fn, w, m, dev):
    """bitwise probe rows (escape columns) + judge rule (rel L2 <= 1e-2, rows <= 5e-2 with the 0.1 floor, probe rows
    <= 1e-3), normal and outlier inputs, each replayed 3x."""
    xp = _probe_x(w, m)
    rp = (xp.double() @ w.double().t()).to(torch.bfloat16).double()
    out = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=dev)
    for _ in range(3):
        out.fill_(float("nan")); fn(xp, out); torch.cuda.synchronize()
        d = float((out.double() - rp).abs().nan_to_num(1e30).max())
        if d != 0.0:
            return False, f"probe rows not exact (max |diff| {d:.2e})"
    worst = 0.0
    for sd, outl in ((11, False), (13, True)):
        x = _inputs(m, sd, outl, dev, w.shape[1])
        ref = x.double() @ w.double().t()
        for _ in range(3):
            out.fill_(float("nan")); fn(x, out); torch.cuda.synchronize()
            o = out.double()
            if not bool(torch.isfinite(o).all()):
                return False, "NaN/Inf"
            err = float((o - ref).norm() / ref.norm())
            rows = (o - ref).norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
            pr = ((x != 0).sum(-1) == 1).nonzero().flatten()
            pe = float(((o[pr] - ref[pr]).norm(dim=1) / ref[pr].norm(dim=1)).max()) if len(pr) else 0.0
            worst = max(worst, err)
            if not (err <= 1e-2 and float(rows.max()) <= 5e-2 and pe <= 1e-3):
                return False, f"err {err:.2e} row {float(rows.max()):.2e} probe {pe:.2e}"
    return True, f"exact probes, relL2 {worst:.2e}"


def _probe(weights, t_start):
    dev = weights["unpooler"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("wqx_probe_m128b_v4", cpp_sources=CPP_WQX, cuda_sources=CUDA_WQX, functions=["wqx_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"],
                      extra_ldflags=["-lcuda"], verbose=False)
    t1 = time.time()
    bx = load_inline("wqx_probe_lts_v1", cpp_sources=CPP_LTS, cuda_sources=CUDA_LTS, functions=["lts_run"],
                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                     extra_ldflags=["-lcuda", "-lcublasLt"], verbose=False)
    _p(f"[MB] {torch.cuda.get_device_name(dev)} compiled wqx {t1 - t0:.0f}s lts {time.time() - t1:.0f}s")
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
    nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
    lt_ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
    RR, RN = (1, 3) if os.environ.get("PROBE_FAST") else (7, 41)
    keep = []
    layer = "unpooler"
    w = weights[layer].contiguous()
    n, K = w.shape
    cn = compress_nat(w)
    KB = cn["KB"]
    cache = {}

    dumf = torch.zeros(1, dtype=torch.float32, device=dev)
    dumi = torch.zeros(1, dtype=torch.int32, device=dev)

    def wqx_runner(c, dbg=None):
        WS, XS, S, ABL = c
        GW = 2 if ABL & 262144 else 1
        starts = wqg_starts(KB, S, 2, 0)
        key = ("wqx", tuple(starts), GW)
        if key not in cache:
            if "wg2" not in cache:
                cache["wg2"] = wg_units(cn["units"], 2)
            cache[key] = (wqg_stream(cache["wg2"], starts, GW), plan_wqx(cn["S"], KB, starts, cn["rows"], cn["cols"], cn["hb"]).to(dev),
                          torch.tensor(starts, dtype=torch.int64))
        ust, esc, kbs = cache[key]
        d = nodbg if dbg is None else dbg
        return lambda x, out: ext.wqx_run(ust, x, out, esc, KB, cn["base"], WS, XS, S, d, ABL, kbs, dumf, dumi)

    def runner(kind, c):
        if kind == "wqx":
            return wqx_runner(c)
        if kind == "mm":
            return lambda x, out: torch.mm(x, w.t(), out=out)
        if kind == "lt":
            if "wt" not in cache:
                cache["wt"] = w.t().contiguous()
            wl = cache["wt"] if c[0] & 1 else w
            cfg = torch.tensor(list(c[1]) + [32 << 20], dtype=torch.int64)
            return lambda x, out: bx.lts_run(x, wl, out, cfg, lt_ws, c[0])
        raise ValueError(kind)

    named = []
    for kind, c in CANDS:
        diag = kind == "wqx" and (c[3] & DIAG) != 0
        nm = f"{kind}{c}" + (" DIAG" if diag else "")
        try:
            fn = runner(kind, c)
            if kind == "wqx" and not diag:
                ok, msg = _check(fn, w, 128, dev)
            else:
                x = _inputs(128, 3, False, dev, K)
                out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
                fn(x, out); torch.cuda.synchronize()
                if diag:
                    ok, msg = True, ""
                else:
                    ref = x.double() @ w.double().t()
                    e = float((out.double() - ref).norm() / ref.norm())
                    ok, msg = e < 1e-2, f"relL2 {e:.1e}"
        except Exception as ex:
            ok, msg = False, str(ex)[:150]
        if not ok:
            _p(f"[MB] {layer} {nm} FAIL {msg}")
            continue
        x = _inputs(128, 3, False, dev, K)
        out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
        keep.extend([x, out])
        named.append((nm, msg, _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
    gs = [g for _, _, g in named] + [gfix]
    tg(gs, 5)
    res = [tg(gs, RN) for _ in range(RR)]
    tf = statistics.median(r[-1] for r in res)
    rows = []
    for i, (nm, msg, _) in enumerate(named):
        v = [r[i] - r[-1] for r in res]
        rows.append((statistics.median(v), min(v), max(v), nm, msg))
    _p(f"[MB] == {layer} m=128 (gfix {tf:.2f}; t = graph - gfix, median of {RR} rounds x {RN} reps [min..max])")
    for t, a, b, nm, msg in sorted(rows):
        _p(f"[MB] {t:6.2f} [{a:6.2f}..{b:6.2f}] {nm}  {msg}")
    del named, gs
    # timelines (globaltimer per CTA; us from the first CTA start): min/median/max over CTAs, median of 9 replays
    for c in TLC:
        try:
            G = (n // 128) * c[2]
            DW = 160 if c[3] & 1048576 else 16
            dbg = torch.zeros(G * DW, dtype=torch.int64, device=dev)
            f = wqx_runner(c, dbg)
            x = _inputs(128, 3, False, dev, K)
            out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
            g = _graph(lambda: f(x, out))
            vals = []
            for _ in range(9):
                dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
                a_ = dbg.view(G, DW).double()
                t0_ = a_[:, 0].min()
                vals.append(torch.where(a_ > 0, (a_ - t0_) / 1e3, torch.full_like(a_, float("nan"))))
            v = torch.stack(vals).nanmedian(dim=0).values
            sms = len(set(int(s_) for s_ in dbg.view(G, DW)[:, 5].tolist()))
            names = {1: "first", 2: "loop", 7: "wg1", 3: "sent", 4: "recvd", 6: "end"}

            def st3(k):
                col = v[:, k]
                col = col[~torch.isnan(col)]
                return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
            _p(f"[MB] TL wqx{c} SMs {sms}: " + " | ".join(f"{names[k]} {st3(k)}" for k in (1, 2, 7, 3, 4, 6)))
            if DW == 160:
                nch = (KB // c[2]) // (2 if c[3] & 262144 else 1)
                for nm_, base_ in (("W", 16), ("x", 80)):
                    a2 = v[:, base_:base_ + nch]
                    med = a2.nanmedian(dim=0).values
                    p90 = a2.nanquantile(0.9, dim=0)
                    idx = [i for i in (0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 15, 20, 24, 28, 31) if i < nch]
                    sl = float((med[nch - 1] - med[4]) / (nch - 5)) if nch > 5 else 0.0
                    _p(f"[MB] ARR-{nm_} wqx{c} med(p90): " + " ".join(f"{i}:{float(med[i]):.2f}({float(p90[i]):.2f})" for i in idx) + f" | slope {sl * 1e3:.0f} ns/chunk")
            del g
        except Exception as ex:
            _p(f"[MB] TL wqx{c} failed: {str(ex)[:120]}")
    # off-bucket m (wqx handles m <= 128: tokens past m are clipped by the TMA store)
    for m in NEAR_M:
        if time.time() - t_start > 260:
            break
        nn = []
        for kind, c in CANDS:
            if kind != "wqx" or (c[3] & DIAG) != 0:
                continue
            fn = wqx_runner(c)
            try:
                ok, msg = _check(fn, w, m, dev)
            except Exception as ex:
                ok, msg = False, str(ex)[:100]
            if not ok:
                _p(f"[MB] near m={m} wqx{c} FAIL {msg}")
            elif c == (4, 3, 2, E2L):
                x = _inputs(m, 3, False, dev, K)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                keep.extend([x, out])
                nn.append((f"wqx{c}", _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        x = _inputs(m, 3, False, dev, K)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        keep.extend([x, out])
        nn.append(("mm", _graph(lambda x=x, out=out: torch.mm(x, w.t(), out=out))))
        gs = [g for _, g in nn] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(3)]
        _p(f"[MB] near {layer} m={m} (all exact wqx configs pass unless listed): " +
           " | ".join(f"{nm} {statistics.median(r[i] - r[-1] for r in res):.2f}" for i, (nm, _) in enumerate(nn)))
        del nn, gs
    _p(f"[MB] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    st["choice"] = "probe_m128b: plain torch kernel_fn"
    try:
        _probe(weights, t_start)
    except Exception as e:
        _p(f"[MB] probe failed: {str(e)[:300]}")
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
    out = sys.argv[1] if len(sys.argv) > 1 else HERE + '/probe_m128b3.py'
    src = (TEMPLATE.replace('@@WQX@@', wqx_source()).replace('@@LTS@@', lts_source())
           .replace('@@CPPWQX@@', CPP_WQX).replace('@@CPPLTS@@', CPP_LTS).replace('@@CANDS@@', repr(CANDS))
           .replace('@@DIAG@@', repr(DIAG)).replace('@@TL@@', repr(TL)).replace('@@NEAR@@', repr(NEAR_M))
           .replace('@@HOST@@', host_helpers()).replace('@@E2L@@', repr(E2L)))
    open(out, 'w').write(src)
    print('wrote', out, len(src))
