# agent_m256: generate the H200 check-run probe scratch/agent_m256/probe_q.py (qkv: wqq split-K kernel).
# kernel_fn is plain torch (passes the 9 tests); prepare() builds src/wqy_body.cu (wqy, m = 256) + src/lts.cu (pinned
# cuBLASLt), checks every exact wqy config (bitwise probe rows at the escape columns vs the bf16-rounded FP64 reference,
# judge-like rel L2 / per-row / probe-row checks, normal + outlier inputs, 3 replays), times everything judge-style (CUDA
# graph of one launch, cold L2: a 256 MB read before every replay, alternating order, RR rounds x RN reps, minus a
# trivial-kernel graph), prints per-CTA timelines + the SM clock (clock64 / globaltimer over the loop of thread 0; the
# compute-only config is a ~19 us tensor-only wgmma loop), checks off-bucket m, and re-prints the result lines at exit.
# usage: python3 scratch/agent_m256/gen_probe.py   -> scratch/agent_m256/probe_m256.py
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# wqy cfg: (WS, XS, S, ABL, TAIL, ROT). Exact: ABL 0 (plain), 4096 AT (asymmetric tail d = TAIL), 8388608 STAG;
# ROT = per-row-tile rotation of the K range start. Diagnostics (+ABL): 10 compute-only, 5 memory-only, 13 x-only,
# 7 W-only, 16 no K-split reduction, 26 compute-only without reduction.
CANDS = {
    "unpooler": [("wqy", (5, 3, 2, 0, 0, 1)), ("wqy", (5, 3, 2, 0, 0, 8)), ("wqy", (5, 3, 2, 4096, 2, 1)),
                 ("wqy", (5, 3, 2, 8388608, 0, 1)),
                 ("wqy", (5, 3, 2, 10, 0, 1)), ("wqy", (5, 3, 2, 5, 0, 1)), ("wqy", (5, 3, 2, 13, 0, 1)),
                 ("wqy", (5, 3, 2, 7, 0, 1)), ("wqy", (5, 3, 2, 16, 0, 1)), ("wqy", (5, 3, 2, 26, 0, 1)),
                 ("wqy", (5, 3, 2, 13, 0, 8)),
                 ("lt", (1, (66, 20, 1, 0, 0, 0, 35, 0, 2))), ("lt", (0, (66, 20, 1, 0, 0, 5, 35, 0, 2))), ("mm", ())],
    "o": [("wqy", (5, 3, 2, 0, 0, 1)), ("wqy", (5, 3, 2, 16, 0, 1)), ("wqy", (5, 3, 2, 10, 0, 1)),
          ("lt", (1, (66, 21, 1, 0, 0, 4, 35, 0, 2))), ("mm", ())],
}
DIAG = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 256 | 16384 | 1048576
TL = {"unpooler": [(5, 3, 2, 0, 0, 1), (5, 3, 2, 10, 0, 1), (5, 3, 2, 0, 0, 8), (5, 3, 2, 16, 0, 1), (5, 3, 2, 5, 0, 1),
                   (5, 3, 2, 4096, 2, 1)],
      "o": [(5, 3, 2, 0, 0, 1)]}
NEAR = [("unpooler", 200, [(5, 3, 2, 0, 0, 1), (5, 3, 2, 4096, 2, 1)]), ("o", 129, [(5, 3, 2, 0, 0, 1)])]


def strip_torch(s):
    return s.replace('#include <torch/extension.h>\n', '').replace('#include <ATen/cuda/CUDAContext.h>\n', '')


def wqy_source():
    cfgs = set()
    for lay in CANDS:
        cfgs |= {c[:4] for k, c in CANDS[lay] if k == "wqy"}
    for lay in TL:
        cfgs |= {c[:4] for c in TL[lay]}
    lst = "#define WQY_LIST(X) " + " ".join(f"X({a}, {b}, {c}, {d})" for a, b, c, d in sorted(cfgs)) + "\n"
    return lst + strip_torch(open(ROOT + '/src/wqy_body.cu').read())


def lts_source():
    return strip_torch(open(ROOT + '/src/lts.cu').read())


CPP_WQY = ("void wqy_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, "
           "int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor rk, int64_t rot);\n")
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
    for name in ("wqy_starts", "_nat_lane_elem", "wqy_ranks", "wqy_orders", "wqy_stream2", "plan_wqy2", "_records"):
        m = re.search(r"^def " + re.escape(name) + r"\(.*?(?=^def |\Z)", yh, re.S | re.M)
        assert m, name
        keep.append(m.group(0).rstrip() + "\n")
    return "_KNAT = None\n\n\n" + "\n\n".join(out) + "\n\n" + "\n\n".join(keep)


TEMPLATE = r'''# okc: problem=muse_bf16_proj
"""probe_m256 (agent_m256): m=256 unpooler / o with wqy (src/wqy_body.cu: 128-row x 256-token CTAs, 2 consumer
warpgroups x m64n256k16 with register-decoded 12-bit weights as the A operand, K split over cluster pairs with a 64 KB
st.async exchange) vs the pinned cuBLASLt configs and torch.mm, timed on the judge GPU, + the SM clock under a
tensor-only and a full load. kernel_fn is plain torch; everything else happens in prepare()."""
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
CUDA_WQY = PRE + r"""@@WQY@@"""
CUDA_LTS = PRE + r"""@@LTS@@"""
CPP_WQY = r"""@@CPPWQY@@"""
CPP_LTS = r"""@@CPPLTS@@"""
CANDS = @@CANDS@@
DIAG = @@DIAG@@
TLC = @@TL@@
NEAR = @@NEAR@@

_OUT = []
atexit.register(lambda: print("\n".join(["[M256-END]"] + _OUT), flush=True))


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
    return True, f"exact, relL2 {worst:.2e}"


def _probe(weights, t_start):
    dev = weights["unpooler"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("wqy_probe_m256_v1", cpp_sources=CPP_WQY, cuda_sources=CUDA_WQY, functions=["wqy_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"],
                      extra_ldflags=["-lcuda"], verbose=False)
    t1 = time.time()
    bx = load_inline("wqy_probe_lts_v1", cpp_sources=CPP_LTS, cuda_sources=CUDA_LTS, functions=["lts_run"],
                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                     extra_ldflags=["-lcuda", "-lcublasLt"], verbose=False)
    _p(f"[M256] {torch.cuda.get_device_name(dev)} compiled wqy {t1 - t0:.0f}s lts {time.time() - t1:.0f}s")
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

    def wqy_runner(layer, c, dbg=None):
        WS, XS, S, ABL, TAIL, ROT = c
        w, cn, un = comp(layer)
        KB = cn["KB"]
        RT = w.shape[0] // 128
        key = (layer, S, TAIL, ROT)
        if key not in cache:
            ranks, orders = wqy_orders(KB, S, RT, TAIL, ROT)
            cache[key] = (wqy_stream2(un, orders), plan_wqy2(cn["S"], KB, orders, cn["rows"], cn["cols"], cn["hb"]).to(dev),
                          torch.tensor(ranks, dtype=torch.int64))
        ust, esc, rk = cache[key]
        d = nodbg if dbg is None else dbg
        return lambda x, out: ext.wqy_run(ust, x, out, esc, KB, cn["base"], WS, XS, S, d, ABL, rk, ROT)

    def runner(layer, kind, c):
        w = comp(layer)[0]
        if kind == "wqy":
            return wqy_runner(layer, c)
        if kind == "mm":
            return lambda x, out: torch.mm(x, w.t(), out=out)
        if kind == "lt":
            if ("wt", layer) not in cache:
                cache[("wt", layer)] = w.t().contiguous()
            wl = cache[("wt", layer)] if c[0] & 1 else w
            cfg = torch.tensor(list(c[1]) + [32 << 20], dtype=torch.int64)
            return lambda x, out: bx.lts_run(x, wl, out, cfg, lt_ws, c[0])
        raise ValueError(kind)

    for layer in CANDS:
        w = comp(layer)[0]
        n, K = w.shape
        named = []
        for kind, c in CANDS[layer]:
            diag = kind == "wqy" and (c[3] & DIAG) != 0
            nm = f"{kind}{c}" + (" DIAG" if diag else "")
            try:
                fn = runner(layer, kind, c)
                if kind == "wqy" and not diag:
                    ok, msg = _check(fn, w, 256, dev)
                else:
                    x = _inputs(256, 3, False, dev, K)
                    out = torch.empty((256, n), dtype=torch.bfloat16, device=dev)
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
                _p(f"[M256] {layer} {nm} FAIL {msg}")
                continue
            x = _inputs(256, 3, False, dev, K)
            out = torch.empty((256, n), dtype=torch.bfloat16, device=dev)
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
        _p(f"[M256] == {layer} m=256 (gfix {tf:.2f}; t = graph - gfix, median of {RR} rounds x {RN} reps [min..max])")
        for t, a, b, nm, msg in sorted(rows):
            _p(f"[M256] {t:6.2f} [{a:6.2f}..{b:6.2f}] {nm}  {msg}")
        del named, gs
    # timelines (globaltimer per CTA; us from the first CTA start): min/median/max over CTAs, median of 9 replays; SM clock
    # = clock64 / globaltimer over the loop (thread 0 of each CTA)
    for layer in TLC:
        w = comp(layer)[0]
        n, K = w.shape
        for c in TLC[layer]:
            try:
                G = (n // 128) * c[2]
                DW = 32
                dbg = torch.zeros(G * DW, dtype=torch.int64, device=dev)
                f = wqy_runner(layer, c, dbg)
                x = _inputs(256, 3, False, dev, K)
                out = torch.empty((256, n), dtype=torch.bfloat16, device=dev)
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
                names = {1: "first", 10: "tail", 2: "loop", 7: "wg1", 3: "sent", 4: "recvd", 6: "end"}

                def st3(k):
                    col = v[:, k]
                    col = col[~torch.isnan(col)]
                    return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
                _p(f"[M256] TL {layer} wqy{c} SMs {sms}: " + " | ".join(f"{names[k]} {st3(k)}" for k in (1, 10, 2, 7, 3, 4, 6)))
                _p(f"[M256] CLK {layer} wqy{c}: SM clock over the loop {statistics.median(clk):.3f} GHz (median CTA, "
                   f"median of 9), loop {statistics.median(lck):.0f} clk")
                del g
            except Exception as ex:
                _p(f"[M256] TL {layer} wqy{c} failed: {str(ex)[:120]}")
    # off-bucket m (tokens past m are zero / stale and never stored)
    for layer, m, cfgs in NEAR:
        if time.time() - t_start > 330:
            break
        w = comp(layer)[0]
        n, K = w.shape
        nn = []
        for c in cfgs:
            fn = wqy_runner(layer, c)
            try:
                ok, msg = _check(fn, w, m, dev)
            except Exception as ex:
                ok, msg = False, str(ex)[:100]
            if not ok:
                _p(f"[M256] near {layer} m={m} wqy{c} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            nn.append((f"wqy{c}", _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        x = _inputs(m, 3, False, dev, K)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        keep.extend([x, out])
        nn.append(("mm", _graph(lambda x=x, out=out: torch.mm(x, w.t(), out=out))))
        gs = [g for _, g in nn] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(3)]
        _p(f"[M256] near {layer} m={m} (exact unless FAIL listed): " +
           " | ".join(f"{nm} {statistics.median(r[i] - r[-1] for r in res):.2f}" for i, (nm, _) in enumerate(nn)))
        del nn, gs
    _p(f"[M256] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    st["choice"] = "probe_m256: plain torch kernel_fn"
    try:
        _probe(weights, t_start)
    except Exception as e:
        _p(f"[M256] probe failed: {str(e)[:300]}")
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
    out = sys.argv[1] if len(sys.argv) > 1 else HERE + '/probe_m256.py'
    src = (TEMPLATE.replace('@@WQY@@', wqy_source()).replace('@@LTS@@', lts_source())
           .replace('@@CPPWQY@@', CPP_WQY).replace('@@CPPLTS@@', CPP_LTS).replace('@@CANDS@@', repr(CANDS))
           .replace('@@DIAG@@', repr(DIAG)).replace('@@TL@@', repr(TL)).replace('@@NEAR@@', repr(NEAR))
           .replace('@@HOST@@', host_helpers()))
    open(out, 'w').write(src)
    print('wrote', out, len(src))
