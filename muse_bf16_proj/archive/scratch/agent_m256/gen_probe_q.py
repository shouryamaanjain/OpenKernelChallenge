# agent_m256: generate the H200 check-run probe scratch/agent_m256/probe_q.py (qkv: wqq split-K compressed kernel).
# kernel_fn is plain torch (passes the 9 tests); prepare() builds src/wqq_body.cu (wqq) + src/dg.cu (production dg) +
# src/lts.cu (pinned cuBLASLt), checks every exact wqq config (bitwise probe rows at the escape columns vs the bf16-rounded
# FP64 reference, judge-like rel L2 / per-row / probe-row checks, normal + outlier inputs, 3 replays), times everything
# judge-style (CUDA graph of one launch, cold L2: a 256 MB read before every replay, alternating order, RR rounds x RN
# reps, minus a trivial-kernel graph), prints timelines + SM clock, checks off-bucket m, re-prints the result lines at exit.
# usage: python3 scratch/agent_m256/gen_probe_q.py   -> scratch/agent_m256/probe_q.py
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# wqq cfg: (WS, XS, NT, S, ABL). Exact: ABL 0 (PLAIN reduction), 4096 (LL), 8388608 STAG. Diagnostics (+ABL): 10
# compute-only, 5 memory-only, 16 no reduction.
CANDS = {
    ("qkv_gate", 128): [("wqq", (8, 6, 128, 7, 0)), ("wqq", (8, 6, 128, 7, 4096)), ("wqq", (8, 6, 128, 7, 8388608)),
                        ("wqq", (10, 4, 128, 7, 0)), ("wqq", (6, 8, 128, 7, 0)),
                        ("wqq", (8, 6, 128, 7, 10)), ("wqq", (8, 6, 128, 7, 5)), ("wqq", (8, 6, 128, 7, 16)),
                        ("dg", (128, 80, 4, 107)), ("mm", ())],
}
DIAG = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 256
TL = {("qkv_gate", 128): [(8, 6, 128, 7, 0), (8, 6, 128, 7, 4096), (8, 6, 128, 7, 10), (8, 6, 128, 7, 16)]}
NEAR = [("qkv_gate", 100, [(8, 6, 128, 7, 0)]), ("qkv_gate", 65, [(8, 6, 128, 7, 0)])]


def strip_torch(s):
    return s.replace('#include <torch/extension.h>\n', '').replace('#include <ATen/cuda/CUDAContext.h>\n', '')


def wqq_source():
    cfgs = set()
    for key in CANDS:
        cfgs |= {(c[0], c[1], c[2], c[4]) for k, c in CANDS[key] if k == "wqq"}
    for key in TL:
        cfgs |= {(c[0], c[1], c[2], c[4]) for c in TL[key]}
    lst = "#define WQQ_LIST(X) " + " ".join(f"X({a}, {b}, {c}, {d})" for a, b, c, d in sorted(cfgs)) + "\n"
    return lst + strip_torch(open(ROOT + '/src/wqq_body.cu').read())


CPP_WQQ = ("void wqq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, "
           "int64_t WS, int64_t XS, int64_t NT, torch::Tensor dbg, int64_t abl, torch::Tensor rk, torch::Tensor stg, "
           "torch::Tensor cnt, torch::Tensor tick);\n")
CPP_DG = "void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);\n"
CPP_LTS = "int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);\n"


def host_helpers():
    src = open(ROOT + '/sub_v91.py').read()
    out = []
    for name in ("_d9", "_knat", "compress_nat", "wg_units"):
        m = re.search(r"^def " + re.escape(name) + r"\(.*?(?=^def |^[A-Z_]+ = |^# ----)", src, re.S | re.M)
        assert m, name
        out.append(m.group(0).rstrip() + "\n")
    yh = open(HERE + '/wqy_host.py').read()
    keep = []
    for name in ("_nat_lane_elem", "wqq_orders", "wqy_stream2", "plan_wqy2", "_records"):
        m = re.search(r"^def " + re.escape(name) + r"\(.*?(?=^def |\Z)", yh, re.S | re.M)
        assert m, name
        keep.append(m.group(0).rstrip() + "\n")
    return "_KNAT = None\n\n\n" + "\n\n".join(out) + "\n\n" + "\n\n".join(keep)


TEMPLATE = r'''# okc: problem=muse_bf16_proj
"""probe_q (agent_m256): qkv m=128 with wqq (src/wqq_body.cu: 128-row x 128-token CTAs, 2 consumer warpgroups x
m64n128k16 with register-decoded 12-bit weights as the A operand, K split 7 ways over 126 CTAs with a global FP32
reduction) vs the production dense dg kernel, pinned cuBLASLt and torch.mm on the judge GPU. kernel_fn is plain
torch; everything else happens in prepare()."""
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
CUDA_WQQ = PRE + r"""@@WQQ@@"""
CUDA_DG = PRE + r"""@@DG@@"""
CUDA_LTS = PRE + r"""@@LTS@@"""
CPP_WQQ = r"""@@CPPWQQ@@"""
CPP_DG = r"""@@CPPDG@@"""
CPP_LTS = r"""@@CPPLTS@@"""
CANDS = @@CANDS@@
DIAG = @@DIAG@@
TLC = @@TL@@
NEAR = @@NEAR@@

_OUT = []
atexit.register(lambda: print("\n".join(["[PQ-END]"] + _OUT), flush=True))


def _p(line, keep=True):
    if keep:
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
    K = w.shape[1]
    cols = (torch.argsort(w.float().abs().flatten())[:4 * m] % K).tolist()
    g = torch.Generator(device=w.device).manual_seed(7)
    x = torch.zeros((m, K), device=w.device)
    for i in range(m):
        c = cols[i] if i % 2 == 0 else int(torch.randint(K, (1,), generator=g, device=w.device))
        x[i, c] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    return x.to(torch.bfloat16)


def _check(fn, w, m, dev):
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
    return True, f"exact, relL2 {worst:.2e}"


def _probe(weights, t_start):
    dev = weights["qkv_gate"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("wqq_probe_q_v1", cpp_sources=CPP_WQQ, cuda_sources=CUDA_WQQ, functions=["wqq_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"],
                      extra_ldflags=["-lcuda"], verbose=False)
    t1 = time.time()
    dgx = load_inline("wqq_probe_dg_v1", cpp_sources=CPP_DG, cuda_sources=CUDA_DG, functions=["dg_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    t2 = time.time()
    bx = load_inline("wqq_probe_lts_v1", cpp_sources=CPP_LTS, cuda_sources=CUDA_LTS, functions=["lts_run"],
                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                     extra_ldflags=["-lcuda", "-lcublasLt"], verbose=False)
    _p(f"[PQ] {torch.cuda.get_device_name(dev)} compiled wqq {t1 - t0:.0f}s dg {t2 - t1:.0f}s lts {time.time() - t2:.0f}s")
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
    cache = {}

    def comp(layer):
        if layer not in cache:
            w = weights[layer].contiguous()
            cn = compress_nat(w)
            cache[layer] = (w, cn, wg_units(cn["units"], 2))
        return cache[layer]

    def wqq_runner(layer, c, dbg=None):
        WS, XS, NT, S, ABL = c
        w, cn, un = comp(layer)
        KB = cn["KB"]
        RT = w.shape[0] // 128
        key = (layer, S)
        if key not in cache:
            ranks, orders = wqq_orders(KB, S, RT)
            cache[key] = (wqy_stream2(un, orders), plan_wqy2(cn["S"], KB, orders, cn["rows"], cn["cols"], cn["hb"]).to(dev),
                          torch.tensor(ranks, dtype=torch.int64))
        ust, esc, rk = cache[key]
        # per-config split-K state (monotonic counters / epochs; staging zeroed once)
        stg = torch.zeros(RT * S * (NT // 8) * 256 * 8, dtype=torch.float32, device=dev)
        cnt = torch.zeros(RT, dtype=torch.int32, device=dev)
        tick = torch.zeros(RT * S, dtype=torch.int32, device=dev)
        keep.extend([stg, cnt, tick])
        d = nodbg if dbg is None else dbg
        return lambda x, out: ext.wqq_run(ust, x, out, esc, KB, cn["base"], WS, XS, NT, d, ABL, rk, stg, cnt, tick)

    def runner(layer, kind, c):
        w = comp(layer)[0]
        if kind == "wqq":
            return wqq_runner(layer, c)
        if kind == "mm":
            return lambda x, out: torch.mm(x, w.t(), out=out)
        if kind == "dg":
            return lambda x, out: dgx.dg_run(w, x, out, c[0], c[1], c[2], c[3], nodbg)
        if kind == "lt":
            if ("wt", layer) not in cache:
                cache[("wt", layer)] = w.t().contiguous()
            wl = cache[("wt", layer)] if c[0] & 1 else w
            cfg = torch.tensor(list(c[1]) + [32 << 20], dtype=torch.int64)
            return lambda x, out: bx.lts_run(x, wl, out, cfg, lt_ws, c[0])
        raise ValueError(kind)

    for (layer, m) in CANDS:
        w = comp(layer)[0]
        n, K = w.shape
        named = []
        for kind, c in CANDS[(layer, m)]:
            diag = kind == "wqq" and (c[4] & DIAG) != 0
            nm = f"{kind}{c}" + (" DIAG" if diag else "")
            try:
                fn = runner(layer, kind, c)
                if kind == "wqq" and not diag:
                    ok, msg = _check(fn, w, m, dev)
                else:
                    x = _inputs(m, 3, False, dev, K)
                    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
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
                _p(f"[PQ] {layer} m={m} {nm} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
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
        _p(f"[PQ] == {layer} m={m} (gfix {tf:.2f}; t = graph - gfix, median of {RR} rounds x {RN} reps [min..max])")
        for t, a, b, nm, msg in sorted(rows):
            _p(f"[PQ] {t:6.2f} [{a:6.2f}..{b:6.2f}] {nm}  {msg}")
        del named, gs
    for (layer, m) in TLC:
        w = comp(layer)[0]
        n, K = w.shape
        for c in TLC[(layer, m)]:
            try:
                G = (n // 128) * c[3]
                DW = 32
                dbg = torch.zeros(G * DW, dtype=torch.int64, device=dev)
                f = wqq_runner(layer, c, dbg)
                x = _inputs(m, 3, False, dev, K)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                g = _graph(lambda: f(x, out))
                vals, clk, lck = [], [], []
                for _ in range(9):
                    dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
                    a_ = dbg.view(G, DW).double()
                    t0_ = a_[:, 0].min()
                    vals.append(torch.where(a_ > 0, (a_ - t0_) / 1e3, torch.full_like(a_, float("nan"))))
                    clk.append(float(((a_[:, 9] - a_[:, 8]) / (a_[:, 2] - a_[:, 1]).clamp(min=1)).median()))
                    lck.append(float((a_[:, 9] - a_[:, 8]).median()))
                v = torch.stack(vals).nanmedian(dim=0).values
                sms = len(set(int(s_) for s_ in dbg.view(G, DW)[:, 5].tolist()))
                names = {1: "first", 2: "loop", 7: "wg1", 3: "staged", 4: "synced", 6: "end"}

                def st3(k):
                    col = v[:, k]
                    col = col[~torch.isnan(col)]
                    return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
                _p(f"[PQ] TL {layer} m={m} wqq{c} SMs {sms}: " + " | ".join(f"{names[k]} {st3(k)}" for k in (1, 2, 7, 3, 4, 6)))
                _p(f"[PQ] CLK {layer} wqq{c}: SM clock {statistics.median(clk):.3f} GHz, loop {statistics.median(lck):.0f} clk")
                del g
            except Exception as ex:
                _p(f"[PQ] TL {layer} wqq{c} failed: {str(ex)[:120]}")
    for layer, m, cfgs in NEAR:
        if time.time() - t_start > 330:
            break
        w = comp(layer)[0]
        n, K = w.shape
        nn = []
        for c in cfgs:
            fn = wqq_runner(layer, c)
            try:
                ok, msg = _check(fn, w, m, dev)
            except Exception as ex:
                ok, msg = False, str(ex)[:100]
            if not ok:
                _p(f"[PQ] near {layer} m={m} wqq{c} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            nn.append((f"wqq{c}", _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        for kind, c in (("dg", (128, 80, 4, 107)), ("mm", ())):
            fn = runner(layer, kind, c)
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            nn.append((kind, _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        gs = [g for _, g in nn] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(3)]
        _p(f"[PQ] near {layer} m={m} (exact unless FAIL listed): " +
           " | ".join(f"{nm} {statistics.median(r[i] - r[-1] for r in res):.2f}" for i, (nm, _) in enumerate(nn)))
        del nn, gs
    _p(f"[PQ] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    st["choice"] = "probe_q: plain torch kernel_fn"
    try:
        _probe(weights, t_start)
    except Exception as e:
        _p(f"[PQ] probe failed: {str(e)[:300]}")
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
    out = sys.argv[1] if len(sys.argv) > 1 else HERE + '/probe_q.py'
    src = (TEMPLATE.replace('@@WQQ@@', wqq_source()).replace('@@DG@@', strip_torch(open(ROOT + '/src/dg.cu').read()))
           .replace('@@LTS@@', strip_torch(open(ROOT + '/src/lts.cu').read()))
           .replace('@@CPPWQQ@@', CPP_WQQ).replace('@@CPPDG@@', CPP_DG).replace('@@CPPLTS@@', CPP_LTS)
           .replace('@@CANDS@@', repr(CANDS)).replace('@@DIAG@@', repr(DIAG)).replace('@@TL@@', repr(TL))
           .replace('@@NEAR@@', repr(NEAR)).replace('@@HOST@@', host_helpers()))
    open(out, 'w').write(src)
    print('wrote', out, len(src))
