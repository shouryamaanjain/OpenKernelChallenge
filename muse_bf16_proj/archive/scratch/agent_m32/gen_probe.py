# agent_m32: generate the H200 check-run probe scratch/agent_m32/probe_m32.py.
# kernel_fn is plain torch (passes the 9 tests). prepare() builds one extension (xq = src/m32_body.cu, plus the v98
# baseline kernels wq = src/wq.cu and ol = src/ol.cu), checks every exact xq config (bitwise one-hot probe rows at the
# escape columns vs the bf16-rounded FP64 reference + judge-like rel L2 / per-row checks, repeated), times everything
# judge-style per shape (CUDA graph of one launch, cold L2 = a 256 MB read before every replay, alternating order,
# RR rounds x RN reps, minus a trivial-kernel graph), prints per-CTA timelines of chosen configs, and re-prints all
# result lines at exit (the judge log keeps only the last 16 KB).
# usage: python3 scratch/agent_m32/gen_probe.py [out.py]
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# xq cfg: (NT, NWG, CL, KQ, GW, WS, XC, XS, XR, ABL[, LA]); ABL: 1 no wgmma, 2 no x data, 4 no W data, 8 no VE (diagnostics)
# wq cfg: (NT, NWG, CL, WS, XS, DPX, KQ, SO, GS) (v98 picks); ol cfg: (NT,)
SHAPES = [
    ("pooler", 32, [
        ("wq", (32, 1, 2, 12, 12, 1, 4, 1, 0)),
        ("xq", (32, 1, 2, 4, 4, 4, 4, 4, 0, 0)), ("xq", (32, 1, 2, 4, 4, 5, 4, 5, 0, 0)), ("xq", (32, 1, 2, 4, 4, 3, 4, 3, 0, 0)),
        ("xq", (32, 1, 2, 4, 4, 4, 4, 4, 2, 0)), ("xq", (32, 1, 2, 4, 4, 5, 4, 5, 2, 0)),
        ("xq", (32, 1, 2, 4, 4, 4, 4, 4, 0, 8)), ("xq", (32, 1, 2, 4, 4, 4, 4, 4, 0, 2)), ("xq", (32, 1, 2, 4, 4, 4, 4, 4, 0, 4)),
        ("xq", (32, 1, 2, 4, 4, 4, 4, 4, 0, 1)),
    ]),
    ("unpooler", 32, [
        ("wq", (32, 1, 1, 3, 8, 1, 4, 1, 2)), ("wq", (32, 1, 1, 16, 8, 1, 4, 1, 0)),
        ("xq", (32, 2, 2, 2, 2, 3, 4, 8, 1, 0)),
        ("xq", (32, 1, 1, 4, 4, 4, 4, 4, 0, 0)), ("xq", (32, 1, 1, 4, 4, 5, 4, 5, 0, 0)), ("xq", (32, 1, 1, 4, 4, 3, 4, 3, 0, 0)),
        ("xq", (32, 1, 1, 4, 4, 4, 4, 4, 2, 0)), ("xq", (32, 1, 1, 4, 4, 5, 4, 5, 2, 0)),
        ("xq", (32, 1, 1, 4, 4, 4, 4, 4, 0, 0, 1)),
        ("xq", (32, 2, 2, 2, 2, 3, 4, 8, 1, 8)), ("xq", (32, 2, 2, 2, 2, 3, 4, 8, 1, 2)), ("xq", (32, 2, 2, 2, 2, 3, 4, 8, 1, 4)),
        ("xq", (32, 1, 1, 4, 4, 4, 4, 4, 0, 8)), ("xq", (32, 1, 1, 4, 4, 4, 4, 4, 0, 2)),
    ]),
    ("qkv_gate", 32, [
        ("wq", (32, 1, 3, 16, 12, 1, 4, 1, 0)),
        ("xq", (32, 1, 3, 4, 4, 4, 4, 4, 0, 0)), ("xq", (32, 1, 3, 4, 4, 5, 4, 5, 0, 0)),
        ("xq", (32, 1, 3, 4, 4, 4, 4, 4, 2, 0)), ("xq", (32, 1, 3, 4, 4, 5, 4, 5, 2, 0)),
        ("xq", (32, 1, 3, 4, 4, 4, 4, 4, 0, 8)), ("xq", (32, 1, 3, 4, 4, 4, 4, 4, 0, 2)),
    ]),
    ("o", 32, [
        ("ol", (32,)),
        ("xq", (32, 1, 1, 4, 4, 4, 4, 4, 1, 0)), ("xq", (32, 1, 1, 4, 4, 4, 4, 4, 0, 0)), ("xq", (32, 1, 1, 2, 2, 8, 2, 8, 1, 0)),
        ("xq", (32, 1, 1, 4, 4, 4, 4, 4, 1, 0, 1)),
        ("xq", (32, 1, 1, 4, 4, 4, 4, 4, 1, 8)), ("xq", (32, 1, 1, 4, 4, 4, 4, 4, 1, 2)),
    ]),
    # m=16 (rd = the v98 picks: (MT, ST, WK, CS, KUC, code))
    ("unpooler", 16, [("rd", (2, 2, 4, 1, 16, 8388657)), ("xq", (16, 1, 1, 4, 4, 3, 4, 16, 1, 0)), ("xq", (16, 2, 2, 2, 2, 3, 4, 8, 1, 0))]),
    ("pooler", 16, [("rd", (2, 2, 8, 1, 16, 8388721)), ("xq", (16, 1, 2, 4, 4, 3, 4, 16, 1, 0))]),
    ("qkv_gate", 16, [("rd", (2, 1, 4, 4, 8, 8438883)), ("xq", (16, 1, 3, 4, 4, 4, 4, 11, 1, 0))]),
    ("o", 16, [("rd", (2, 1, 4, 1, 4, 8389731)), ("ol", (16,)), ("xq", (16, 1, 1, 4, 4, 4, 4, 4, 1, 0))]),
]
# timelines (globaltimer per CTA, us from the first CTA start)
TL = [("pooler", 32, (32, 1, 2, 4, 4, 4, 4, 4, 0, 0)), ("pooler", 32, (32, 1, 2, 4, 4, 4, 4, 4, 2, 0)), ("unpooler", 32, (32, 2, 2, 2, 2, 3, 4, 8, 1, 0)),
      ("unpooler", 32, (32, 1, 1, 4, 4, 4, 4, 4, 0, 0)), ("qkv_gate", 32, (32, 1, 3, 4, 4, 4, 4, 4, 0, 0)),
      ("o", 32, (32, 1, 1, 4, 4, 4, 4, 4, 1, 0))]


def strip_torch(s):
    return s.replace('#include <torch/extension.h>\n', '').replace('#include <ATen/cuda/CUDAContext.h>\n', '')


def cuda_source():
    xcfgs = sorted({tuple(c[:10]) for _, _, cl in SHAPES for k, c in cl if k == "xq"} | {c for _, _, c in TL})
    xq = open(ROOT + '/src/m32_body.cu').read().replace('// @@WGRS@@', open(ROOT + '/src/wgrs.inc').read())
    src = "#define XQ_LIST(X) " + " ".join("X(%s)" % ", ".join(map(str, c)) for c in xcfgs) + "\n" + strip_torch(xq)
    wcfgs = sorted({c for _, _, cl in SHAPES for k, c in cl if k == "wq"})
    wl = " ".join(f"X({c[0]}, {c[1]}, {c[2]}, {c[3]}, {c[4]}, {c[5] + 1280 * c[8]}, {c[6]})" for c in wcfgs)
    src += "\n#define WQ_LIST(X) " + wl + "\n" + strip_torch(open(ROOT + '/src/wq.cu').read())
    src += "\n" + strip_torch(open(ROOT + '/src/ol.cu').read())
    rcfgs = sorted({c for _, _, cl in SHAPES for k, c in cl if k == "rd"})
    src += "\n#define RD_XLIST " + " ".join("RDX(%s)" % ", ".join(map(str, c)) for c in rcfgs) + "\n"
    src += strip_torch(open(ROOT + '/src/rd.cu').read())
    return src


CPP = ("void xq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor vek, int64_t base, torch::Tensor cfg, torch::Tensor dbg);\n"
       "void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp);\n"
       "void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);\n"
       "void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);\n")


def host_helpers():
    src = open(ROOT + '/sub_v98.py').read()
    out = []
    for name in ("_d9", "_knat", "compress_nat", "nat_lane_elem", "wq_stream", "wg_units", "plan_wq", "compress_bf16",
                 "decode_units", "plan_rd_ve"):
        m = re.search(r"^def " + re.escape(name) + r"\(.*?(?=^def |^[A-Z_]+ = |^# ----|^# host side)", src, re.S | re.M)
        assert m, name
        out.append(m.group(0).rstrip() + "\n")
    xh = open(HERE + '/xq_host.py').read()
    xh = xh[xh.index("def xq_pack"):]
    return "\n\n".join(out) + "\n\n" + xh


TEMPLATE = r'''# okc: problem=muse_bf16_proj
"""probe_m32 (agent_m32): m=32 (and m=16) projections with xq (src/m32_body.cu: big TMA chunks, x resident or
staged with W, VE escape corrections off the tail, distributed epilogue) vs the v98 kernels (wq, ol) on the judge GPU.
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


PRE = r"""#include <c10/cuda/CUDAStream.h>
namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }
"""
CUDA_SRC = PRE + r"""@@CUDA@@"""
CPP_SRC = r"""@@CPP@@"""
SHAPES = @@SHAPES@@
TLC = @@TL@@

_OUT = []
atexit.register(lambda: print("\n".join(["[M32-END]"] + _OUT), flush=True))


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
    return True, f"exact, relL2 {worst:.2e}"


def _probe(weights, t_start):
    dev = weights["pooler"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("m32_probe_v3", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["xq_run", "wq_run", "ol_run", "rd_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-DRD_NO_LEGACY",
                                         "-DRD_ER4", "-DRD_ESR=16"],
                      extra_ldflags=["-lcuda"], verbose=False)
    _p(f"[M32] {torch.cuda.get_device_name(dev)} compiled {time.time() - t0:.0f}s")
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
    RR, RN = (1, 3) if os.environ.get("PROBE_FAST") else (7, 41)
    cache = {}

    def cn_of(layer):
        if ("cn", layer) not in cache:
            cache[("cn", layer)] = compress_nat(weights[layer].contiguous())
        return cache[("cn", layer)]

    def xq_runner(layer, c, dbg=None):
        w = weights[layer].contiguous()
        cn = cn_of(layer)
        NT, NWG, CL, KQ, GW = c[:5]
        key = ("xq", layer, NWG, CL, KQ, GW)
        if key not in cache:
            cache[key] = xq_pack(cn, w, NWG, CL, KQ, GW)
        pk = cache[key]
        cfg_t = torch.tensor(list(c), dtype=torch.int64)
        d = nodbg if dbg is None else dbg
        return lambda x, out: ext.xq_run(pk["stream"], x, out, pk["esc"], pk["vek"], cn["base"], cfg_t, d), pk

    def wq_runner(layer, c):
        NT, NWG, CL, WS, XS, DPX, KQ, SO, GS = c
        cn = cn_of(layer)
        key = ("wq", layer, NWG, CL, KQ, SO, GS)
        if key not in cache:
            KB = cn["KB"]
            un = wg_units(cn["units"], NWG)
            if SO:
                un = wq_stream(un, KB, CL)
            if GS:
                gw = 1 << GS
                un = un.view(un.shape[0] // gw, gw, un.shape[1], un.shape[2]).permute(0, 2, 1, 3).contiguous()
            esc = plan_wq(cn["S"], KB, NWG, CL, cn["rows"], cn["cols"], cn["hb"], KQ).to(dev)
            cache[key] = (un, esc)
        un, esc = cache[key]
        ad = ((DPX % 20) << 16) | (KQ << 20) | (SO << 24) | ((DPX // 20) << 25) | (GS << 33)
        return lambda x, out: ext.wq_run(un, x, out, esc, cn["KB"], cn["base"], NT, NWG, CL, WS, XS, nodbg, ad)

    def rd_runner(layer, c):
        MT, ST, WK, CS, KUC, code = c
        w = weights[layer].contiguous()
        if ("cb", layer) not in cache:
            cache[("cb", layer)] = compress_bf16(w)
        comp = cache[("cb", layer)]
        S, KB = comp["S"], comp["KB"]
        KU = KB // CS // WK
        key = ("rd", layer, WK, CS)
        if key not in cache:
            un = comp["units"].view(S, 1, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
            esc = plan_rd_ve(S, KB, WK, CS, comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu(), 1).to(dev)
            cache[key] = (un, esc)
        un, esc = cache[key]
        return lambda x, out: ext.rd_run(un, x, out, esc, KB, comp["base"], MT, ST, WK, CS, 1, code)

    def ol_runner(layer, c):
        w = weights[layer].contiguous()
        return lambda x, out: ext.ol_run(w, x, out, c[0])

    for layer, m, cands in SHAPES:
        if time.time() - t_start > 230:
            _p(f"[M32] time budget: skipping {layer} m={m}")
            continue
        w = weights[layer].contiguous()
        n, K = w.shape
        named, keep = [], []
        for kind, c in cands:
            diag = kind == "xq" and c[9] != 0
            nm = f"{kind}{c}" + (" DIAG" if diag else "")
            try:
                extra = ""
                if kind == "xq":
                    fn, pk = xq_runner(layer, c)
                    extra = f" esc/warp {pk['max_warp']} /CTA {pk['max_cta']}"
                elif kind == "wq":
                    fn = wq_runner(layer, c)
                elif kind == "rd":
                    fn = rd_runner(layer, c)
                else:
                    fn = ol_runner(layer, c)
                if kind == "xq" and not diag:
                    ok, msg = _check(fn, w, m, dev)
                else:
                    x = _inputs(m, 3, False, dev, K)
                    out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                    fn(x, out); torch.cuda.synchronize()
                    ref = x.double() @ w.double().t()
                    e = float((out.double() - ref).norm() / ref.norm())
                    ok, msg = (True, "") if diag else (e < 1e-2, f"relL2 {e:.1e}")
                msg += extra
            except Exception as ex:
                ok, msg = False, str(ex)[:150]
            if not ok:
                _p(f"[M32] {layer} m={m} {nm} FAIL {msg}")
                continue
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            named.append((nm, msg, _graph(lambda fn=fn, x=x, out=out: fn(x, out))))
        if not named:
            continue
        gs = [g for _, _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(RR)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, msg, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm, msg))
        _p(f"[M32] == {layer} m={m} (gfix {tf:.2f}; t = graph - gfix, median of {RR} x {RN} [min..max])")
        for t, a, b, nm, msg in sorted(rows):
            _p(f"[M32] {t:6.2f} [{a:6.2f}..{b:6.2f}] {nm}  {msg}")
        del named, gs
    # timelines: stamps 1 first W chunk, 2 loop end (warp 0), 10 loop end (last warp), 3 after VE, 4 after the K-phase
    # hand-over, 6 cluster exchange, 9 helper staging done, 7 end
    for layer, m, c in TLC:
        if time.time() - t_start > 260:
            break
        try:
            w = weights[layer]
            n, K = w.shape
            G = (n // (64 * c[1])) * c[2]
            dbg = torch.zeros(G * 16, dtype=torch.int64, device=dev)
            f, _ = xq_runner(layer, c, dbg)
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            g = _graph(lambda: f(x, out))
            vals = []
            for _ in range(9):
                dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
                a_ = dbg.view(G, 16).double()
                t0_ = a_[:, 0].min()
                vals.append(torch.where(a_ > 0, (a_ - t0_) / 1e3, torch.full_like(a_, float("nan"))))
            v = torch.stack(vals).nanmedian(dim=0).values
            sms = len(set(int(s_) for s_ in dbg.view(G, 16)[:, 5].tolist()))
            names = {1: "first", 2: "loop", 10: "lastw", 3: "ve", 4: "kq", 6: "xchg", 9: "stg", 7: "end"}

            def st3(k):
                col = v[:, k]
                col = col[~torch.isnan(col)]
                return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
            _p(f"[M32] TL {layer} m={m} xq{c} SMs {sms}: " + " | ".join(f"{names[k]} {st3(k)}" for k in (1, 2, 10, 3, 4, 6, 9, 7)))
            del g
        except Exception as ex:
            _p(f"[M32] TL {layer} xq{c} failed: {str(ex)[:120]}")
    _p(f"[M32] done {time.time() - t_start:.0f}s")


def prepare(weights: Weights):
    t_start = time.time()
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    try:
        _probe(weights, t_start)
    except Exception as e:
        _p(f"[M32] probe failed: {str(e)[:300]}")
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
    out = sys.argv[1] if len(sys.argv) > 1 else HERE + '/probe_m32.py'
    src = (TEMPLATE.replace('@@CUDA@@', cuda_source()).replace('@@CPP@@', CPP).replace('@@SHAPES@@', repr(SHAPES))
           .replace('@@TL@@', repr(TL)).replace('@@HOST@@', host_helpers()))
    open(out, 'w').write(src)
    print('wrote', out, len(src))
