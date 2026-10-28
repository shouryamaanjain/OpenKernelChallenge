# agent_m128: generate the H200 check-run probe scratch/agent_m128/probe_wqg.py.
# kernel_fn is plain torch (passes the 9 tests); prepare() builds src/wqg_body.cu (wqg) and the current m=128 picks
# (dg for qkv, pinned cuBLASLt for pooler / unpooler, the 64-row wq configs), checks every exact wqg config (bitwise
# probe rows at the escape columns vs the bf16-rounded FP64 reference, judge-like rel L2 / per-row check, 3 replays),
# times everything judge-style (CUDA graph of one launch, cold L2: a 256 MB read before every replay, alternating
# order, RR rounds x RN reps, minus a trivial-kernel graph), prints per-CTA timelines of the main wqg configs, checks
# off-bucket m = 100, and re-prints all result lines at exit (the log keeps only the last 16 KB).
# usage: python3 scratch/agent_m128/gen_probe.py   -> scratch/agent_m128/probe_wqg.py
import inspect, os, re, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# per layer: (kind, cfg). wqg (WS, XS, CL, S, ABL); ABL != 0 = diagnostics (timed, not checked): 10 compute-only
# (no W / x data), 5 memory-only (no wgmma, no decode dependency), 16 no K-split reduction (loop + store only)
# dg (MT, NC, CL, STG) | lt (layout, 9-value config) | wq (NT, NWG, CL, WS, XS, DP, KQ) | mm (torch.mm)
# wqg cfg: (WS, XS, CL, S, ABL, SKEW). ABL exact options: 32 DS (direct BF16 stores), 64 XE, 128 SC, 256 DO (distributed
# owners), 2048 EXD (2-step exchange), 4096 EXE (dedicated remote buffer, no cluster barrier), 8192 GW2 (24 KB W
# copies), 32768 RB (remote piece by bulk DSMEM copy); SKEW = k-blocks moved to the owner ranks. Diagnostics (timed
# only): + 10 compute-only (no W / x data), + 5 memory-only (no wgmma, no decode dependency), + 7 W stream only,
# + 13 x stream only.
B = 32 | 64 | 128 | 2048 | 4096 | 32768          # 39136: EXE + EXD + XE + SC + RB + DS
B_CL = 32 | 64 | 128 | 2048 | 32768              # cluster-barrier exchange (no dedicated buffer: deeper rings)
G2 = 8192
CANDS = {
    "qkv_gate": [("wqg", (8, 5, 2, 7, B | 256, 0)), ("wqg", (8, 5, 2, 7, B, 2)), ("wqg", (4, 5, 2, 7, B | 256 | G2, 0)),
                 ("wqg", (3, 6, 2, 7, B | 256 | G2, 0)), ("wqg", (8, 6, 2, 7, B_CL | 256, 0)),
                 ("wqg", (8, 5, 2, 7, B | 256 | 10, 0)), ("wqg", (8, 5, 2, 7, B | 256 | 5, 0)),
                 ("wqg", (8, 5, 2, 7, B | 256 | 7, 0)), ("wqg", (8, 5, 2, 7, B | 256 | 13, 0)),
                 ("dg", (128, 80, 4, 107)), ("wq", (128, 1, 3, 8, 8, 1, 4)), ("mm", ())],
    "pooler": [("wqg", (8, 5, 2, 4, B, 3)), ("wqg", (4, 5, 2, 4, B | G2, 2)), ("wqg", (8, 5, 2, 4, B | 256, 0)),
               ("wqg", (3, 6, 2, 4, B | G2, 2)), ("wqg", (8, 6, 2, 4, B_CL, 3)),
               ("wqg", (8, 5, 2, 4, B | 10, 3)), ("wqg", (8, 5, 2, 4, B | 5, 3)),
               ("wqg", (8, 5, 2, 4, B | 7, 3)), ("wqg", (8, 5, 2, 4, B | 13, 3)),
               ("lt", (3, (66, 15, 1, 0, 0, 5, 35, 0, 5))), ("wq", (128, 1, 2, 12, 8, 1, 4)), ("mm", ())],
    "unpooler": [("wqg", (7, 6, 2, 2, B, 0)), ("wqg", (3, 6, 2, 2, B | G2, 0)), ("wqg", (4, 5, 2, 2, B | G2, 0)),
                 ("wqg", (8, 6, 2, 2, B_CL, 0)),
                 ("wqg", (7, 6, 2, 2, B | 10, 0)), ("wqg", (7, 6, 2, 2, B | 5, 0)),
                 ("wqg", (7, 6, 2, 2, B | 7, 0)), ("wqg", (7, 6, 2, 2, B | 13, 0)),
                 ("lt", (3, (66, 18, 1, 0, 0, 4, 35, 0, 5))), ("wq", (128, 1, 1, 12, 8, 1, 4)), ("mm", ())],
}
TL = {"qkv_gate": [(8, 5, 2, 7, B | 256, 0)], "pooler": [(8, 5, 2, 4, B, 3)], "unpooler": [(7, 6, 2, 2, B, 0)]}
NEAR_M = [100]   # off-bucket m: every exact wqg config checked (judge checker + bitwise probe rows), best timed vs mm


def strip_torch(s):
    return s.replace('#include <torch/extension.h>\n', '').replace('#include <ATen/cuda/CUDAContext.h>\n', '')


def wqg_source():
    cfgs = sorted({c for L in CANDS for k, c in CANDS[L] if k == "wqg"})
    lst = "#define WQG_LIST(X) " + " ".join(f"X(2, {a}, {b}, {c}, {d}, {e})" for a, b, c, d, e in sorted({c_[:5] for c_ in cfgs})) + "\n"
    return lst + strip_torch(open(ROOT + '/src/wqg_body.cu').read())


def base_source():
    wqc = sorted({c for L in CANDS for k, c in CANDS[L] if k == "wq"})
    lst = "#define WQ_LIST(X) " + " ".join(f"X({a}, {b}, {c}, {d}, {e}, {f}, {g})" for a, b, c, d, e, f, g in wqc) + "\n"
    dg = open(ROOT + '/src/dg.cu').read()
    full_dgl = re.search(r"  DGL\(64, 64, 1, 8\).*?\n(  DG[LP]\(.*\n)*", dg)
    assert full_dgl, "dg instantiation list not found"
    dg = dg.replace(full_dgl.group(0), "  DGP(128, 80, 4, 7)\n")
    srcs = [lst, strip_torch(open(ROOT + '/src/wq.cu').read()), strip_torch(dg), strip_torch(open(ROOT + '/src/lts.cu').read())]
    return "\n".join(srcs)


CPP_WQG = ("void wqg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor stg, "
           "torch::Tensor sync, int64_t KB, int64_t base, int64_t KQ, int64_t WS, int64_t XS, int64_t CL, int64_t S, "
           "torch::Tensor dbg, int64_t abl, torch::Tensor kbs);\n")
CPP_BASE = ("void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, "
            "int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp);\n"
            "void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);\n"
            "int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);\n")


def host_helpers():
    src = open(ROOT + '/sub_v91.py').read()
    out = []
    for name in ("_d9", "_knat", "compress_nat", "nat_lane_elem", "wg_units", "wq_stream", "plan_wq"):
        m = re.search(r"^def " + re.escape(name) + r"\(.*?(?=^def |^[A-Z_]+ = |^# ----)", src, re.S | re.M)
        assert m, name
        out.append(m.group(0).rstrip() + "\n")
    wh = open(HERE + '/wqg_host.py').read()
    wh = wh[wh.index("def wqg_starts"):]
    return "_KNAT = None\n\n\n" + "\n\n".join(out) + "\n\n" + wh


TEMPLATE = r'''# okc: problem=muse_bf16_proj
"""probe_wqg (agent_m128): m=128 qkv_gate / pooler / unpooler with wqg (src/wqg_body.cu: 128-row CTAs, 4 consumer
warpgroups, register-decoded 12-bit weights as the wgmma A operand, cluster-pair DSMEM + FP32 staging K-split) vs the
current picks (dg / pinned cuBLASLt / wq) and torch.mm, timed on the judge GPU. kernel_fn is plain torch; everything
else happens in prepare()."""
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
CUDA_WQG = PRE + r"""@@WQG@@"""
CUDA_BASE = PRE + r"""@@BASE@@"""
CPP_WQG = r"""@@CPPWQG@@"""
CPP_BASE = r"""@@CPPBASE@@"""
CANDS = @@CANDS@@
TLC = @@TL@@
NEAR_M = @@NEAR@@

_OUT = []
atexit.register(lambda: print("\n".join(["[WG-END]"] + _OUT), flush=True))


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


def _inputs(m, layer, seed, outliers, dev, K):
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
    <= 1e-3), normal and outlier inputs, each replayed 3x (staging buffer / counters reused across calls)."""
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
        x = _inputs(m, None, sd, outl, dev, w.shape[1])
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
    dev = weights["qkv_gate"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("wqg_probe_v1", cpp_sources=CPP_WQG, cuda_sources=CUDA_WQG, functions=["wqg_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"],
                      extra_ldflags=["-lcuda"], verbose=False)
    t1 = time.time()
    bx = load_inline("wqg_probe_base_v1", cpp_sources=CPP_BASE, cuda_sources=CUDA_BASE, functions=["wq_run", "dg_run", "lts_run"],
                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"],
                     extra_ldflags=["-lcuda", "-lcublasLt"], verbose=False)
    _p(f"[WG] {torch.cuda.get_device_name(dev)} compiled wqg {t1 - t0:.0f}s base {time.time() - t1:.0f}s")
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
    for layer in ("qkv_gate", "pooler", "unpooler"):
        if time.time() - t_start > 230:
            _p(f"[WG] {layer} skipped (time)")
            continue
        w = weights[layer].contiguous()
        n, K = w.shape
        cn = compress_nat(w)
        KB, RT = cn["KB"], n // 128
        cache = {}

        def wqg_runner(c, dbg=None):
            WS, XS, CL, S, ABL, SK = c
            starts = wqg_starts(KB, S, CL, SK)
            GW = 1 << ((ABL >> 13) & 3)
            key = ("wqg", tuple(starts), GW)
            if key not in cache:
                if "wg2" not in cache:
                    cache["wg2"] = wg_units(cn["units"], 2)
                cache[key] = (wqg_stream(cache["wg2"], starts, GW), plan_wqg(cn["S"], KB, starts, cn["rows"], cn["cols"], cn["hb"]).to(dev),
                              torch.tensor(starts, dtype=torch.int64))
            ust, esc, kbs = cache[key]
            stg = torch.empty(max(1, RT * nwr(S, CL) * 8 * 2048), dtype=torch.float32, device=dev)
            sync = torch.zeros(RT * S + RT * 8 * 32, dtype=torch.int32, device=dev)
            keep.extend([stg, sync])
            d = nodbg if dbg is None else dbg
            return lambda x, out: ext.wqg_run(ust, x, out, esc, stg, sync, KB, cn["base"], 2, WS, XS, CL, S, d, ABL, kbs)

        def runner(kind, c):
            if kind == "wqg":
                return wqg_runner(c)
            if kind == "mm":
                return lambda x, out: torch.mm(x, w.t(), out=out)
            if kind == "dg":
                return lambda x, out: bx.dg_run(w, x, out, c[0], c[1], c[2], c[3], nodbg)
            if kind == "lt":
                if "wt" not in cache:
                    cache["wt"] = w.t().contiguous()
                wl = cache["wt"] if c[0] & 1 else w
                cfg = torch.tensor(list(c[1]) + [32 << 20], dtype=torch.int64)
                return lambda x, out: bx.lts_run(x, wl, out, cfg, lt_ws, c[0])
            if kind == "wq":
                NT, NWG, CL, WS, XS, DP, KQ = c
                key = ("wq", NWG, CL, KQ)
                if key not in cache:
                    un = wg_units(cn["units"], NWG)
                    cache[key] = (wq_stream(un, KB, CL), plan_wq(cn["S"], KB, NWG, CL, cn["rows"], cn["cols"], cn["hb"], KQ).to(dev))
                ust, esc = cache[key]
                ad = ((DP % 20) << 16) | (KQ << 20) | (1 << 24)
                return lambda x, out: bx.wq_run(ust, x, out, esc, KB, cn["base"], NT, NWG, CL, WS, XS, nodbg, ad)
            raise ValueError(kind)

        named = []
        for kind, c in CANDS[layer]:
            nm = f"{kind}{c}"
            try:
                fn = runner(kind, c)
                abl = kind == "wqg" and (c[4] & 31) != 0
                if kind == "wqg" and not abl:
                    ok, msg = _check(fn, w, 128, dev)
                else:
                    x = _inputs(128, None, 3, False, dev, K)
                    out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
                    fn(x, out); torch.cuda.synchronize()
                    if abl:
                        ok, msg = True, "ablation"
                    else:
                        ref = x.double() @ w.double().t()
                        e = float((out.double() - ref).norm() / ref.norm())
                        ok, msg = e < 1e-2, f"relL2 {e:.1e}"
            except Exception as ex:
                ok, msg = False, str(ex)[:150]
            if not ok:
                _p(f"[WG] {layer} {nm} FAIL {msg}")
                continue
            x = _inputs(128, None, 3, False, dev, K)
            out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            named.append((nm + (" ABL" if (kind == "wqg" and (c[4] & 31)) else ""), msg, _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        gs = [g for _, _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(RR)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, msg, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm, msg))
        _p(f"[WG] == {layer} m=128 (gfix {tf:.2f}; t = graph - gfix, median of {RR} rounds x {RN} reps [min..max])")
        for t, a, b, nm, msg in sorted(rows):
            _p(f"[WG] {layer} {t:6.2f} [{a:6.2f}..{b:6.2f}] {nm}  {msg if not nm.endswith('ABL') else ''}")
        del named, gs
        # timelines (globaltimer per CTA; us from the first CTA start): min/median/max over CTAs, median of 9 replays
        for c in TLC[layer]:
            try:
                S = c[3]
                G = RT * S
                dbg = torch.zeros(G * 16, dtype=torch.int64, device=dev)
                f = wqg_runner(c, dbg)
                x = _inputs(128, None, 3, False, dev, K)
                out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
                g = _graph(lambda: f(x, out))
                vals = []
                for _ in range(9):
                    dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
                    a_ = dbg.view(G, 16).double()
                    t0_ = a_[:, 0].min()
                    vals.append(torch.where(a_ > 0, (a_ - t0_) / 1e3, torch.full_like(a_, float("nan"))))
                v = torch.stack(vals).nanmedian(dim=0).values
                sms = len(set(int(s_) for s_ in dbg.view(G, 16)[:, 5].tolist()))
                names = {1: "first", 2: "loop", 10: "wg3", 7: "clbar", 8: "sent", 9: "recvd", 3: "xchg", 4: "glob", 6: "end"}

                def st3(k):
                    col = v[:, k]
                    col = col[~torch.isnan(col)]
                    return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
                _p(f"[WG] TL {layer} wqg{c} SMs {sms}: " + " | ".join(f"{names[k]} {st3(k)}" for k in (1, 2, 10, 7, 8, 9, 3, 4, 6)))
                del g
            except Exception as ex:
                _p(f"[WG] TL {layer} wqg{c} failed: {str(ex)[:120]}")
        # off-bucket m
        for m in NEAR_M:
            if time.time() - t_start > 250:
                break
            best = [nm for t, a, b, nm, msg in sorted(rows) if nm.startswith("wqg") and not nm.endswith("ABL")][:1]
            nn = []
            for kind, c in CANDS[layer]:
                if kind != "wqg" or (c[4] & 31) != 0:
                    continue
                fn = wqg_runner(c)
                try:
                    ok, msg = _check(fn, w, m, dev)
                except Exception as ex:
                    ok, msg = False, str(ex)[:100]
                if not ok:
                    _p(f"[WG] near {layer} m={m} wqg{c} FAIL {msg}")
                if ok and f"wqg{c}" in best:
                    x = _inputs(m, None, 3, False, dev, K)
                    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                    keep.extend([x, out])
                    nn.append((f"wqg{c}", _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
            x = _inputs(m, None, 3, False, dev, K)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            nn.append(("mm", _graph(lambda x=x, out=out: torch.mm(x, w.t(), out=out))))
            gs = [g for _, g in nn] + [gfix]
            tg(gs, 5)
            res = [tg(gs, RN) for _ in range(3)]
            _p(f"[WG] near {layer} m={m} (all exact wqg configs pass unless listed): " +
               " | ".join(f"{nm} {statistics.median(r[i] - r[-1] for r in res):.2f}" for i, (nm, _) in enumerate(nn)))
            del nn, gs
    _p(f"[WG] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    st["choice"] = "probe_wqg: plain torch kernel_fn"
    try:
        _probe(weights, t_start)
    except Exception as e:
        _p(f"[WG] probe failed: {str(e)[:300]}")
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
    src = (TEMPLATE.replace('@@WQG@@', wqg_source()).replace('@@BASE@@', base_source())
           .replace('@@CPPWQG@@', CPP_WQG).replace('@@CPPBASE@@', CPP_BASE).replace('@@CANDS@@', repr(CANDS))
           .replace('@@TL@@', repr(TL)).replace('@@NEAR@@', repr(NEAR_M)).replace('@@HOST@@', host_helpers()))
    out = HERE + '/probe_wqg.py'
    open(out, 'w').write(src)
    print('wrote', out, len(src))
