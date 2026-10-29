# agent_m32: generate the H200 check-run probe scratch/agent_m32/probe_qb.py (qkv small-m balance kernel qb3).
# kernel_fn is plain torch (passes the 9 tests). prepare() builds one extension (qb3 = src/m32qb3.cu + the v102 rd picks
# from src/rd.cu, the same source and host packing as sub_v102), checks every qb3 config and the rd picks (bitwise
# one-hot probe rows on EVERY distinct escape column of qkv vs the bf16-rounded FP64 reference, judge-like rel L2 /
# per-row / probe-row checks, interleaved CUDA-graph replays: the LL tags are reset per call), times everything
# judge-style per m (CUDA graph of one launch, cold L2 = a 256 MB read before every replay, alternating order, RR rounds
# x RN reps, minus a trivial-kernel graph), prints per-CTA timelines of the main configs, checks off-bucket m, and
# re-prints all [QB] lines at exit (the judge log keeps only the last 16 KB).
# usage: python3 scratch/agent_m32/gen_probe_qb.py [out.py]
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# qb3 cfg (CP, XS, OPT, PU): OPT 8 staggered polling, 16 HX (helper streams the extras, producers correct their own
# pieces), 32 RG (main warps register-direct, two units in flight, as rd's m=8 pick; else a CP-deep cp.async ring),
# 1 = diagnostic (no publish / combine); PU = main-warp-0 unit after which the combiner polls
HX = 8 | 16
RG = HX | 32
SHAPES = [
    (1, [(2, 1, HX, 1), (2, 1, HX, 2), (2, 1, HX, 3), (2, 2, HX, 2), (2, 1, RG, 2), (2, 2, RG, 1), (2, 1, HX | 1, 0)]),
    (8, [(2, 1, HX, 1), (2, 1, HX, 2), (2, 1, RG, 1), (2, 1, RG, 2), (2, 2, RG, 1), (2, 1, HX | 1, 0), (2, 1, RG | 1, 0)]),
    (16, [(2, 1, HX, 1), (2, 2, RG, 1), (2, 1, HX | 1, 0)]),
]
PICKS = {1: (1, 1, 16, 1, 137447342197), 8: (1, 1, 16, 1, 8389349), 16: (2, 1, 4, 4, 8438883)}   # v102 rd (MT, ST, WK, CS, code)
TL = [(1, (2, 1, HX, 2)), (8, (2, 1, HX, 1)), (8, (2, 1, RG, 1))]
NEAR = [(3, (2, 1, HX, 2)), (5, (2, 1, RG, 1)), (9, (2, 1, HX, 1)), (13, (2, 2, RG, 1))]


def strip_torch(s):
    return s.replace('#include <torch/extension.h>\n', '').replace('#include <ATen/cuda/CUDAContext.h>\n', '')


def mt_of(m):
    return 1 if m <= 8 else 2


def cuda_source():
    cfgs = sorted({(mt_of(m), c[0], c[1], 8, c[2]) for m, cl in SHAPES for c in cl} |
                  {(mt_of(m), c[0], c[1], 8, c[2]) for m, c in TL + NEAR})
    src = "#define QB3_LIST(X) " + " ".join("X(%d, %d, %d, %d, %d)" % c for c in cfgs) + "\n"
    src += strip_torch(open(ROOT + '/src/m32qb3.cu').read())
    rd = sorted({(mt, st, wk, cs, 128 // (cs * wk), code) for mt, st, wk, cs, code in PICKS.values()})
    src += "\n#define RD_XLIST " + " ".join("RDX(%s)" % ", ".join(map(str, c)) for c in rd) + "\n"
    src += strip_torch(open(ROOT + '/src/rd.cu').read())
    return src


CPP = ("void qb3_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor escx, torch::Tensor ll, "
       "int64_t base, int64_t G, int64_t P, int64_t MT, int64_t CP, int64_t XS, int64_t ABL, torch::Tensor dbg, int64_t pu);\n"
       "void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, "
       "int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);\n")


def host_helpers():
    src = open(ROOT + '/sub_v102.py').read()
    out = []
    for name in ("_d9", "compress_bf16", "decode_units", "plan_rd_ve"):
        m = re.search(r"^def " + re.escape(name) + r"\(.*?(?=^def |^[A-Z_]+ = |^# ----|^# [0-9]+-bit)", src, re.S | re.M)
        assert m, name
        out.append(m.group(0).rstrip() + "\n")
    qh = open(HERE + '/qb_host.py').read()
    for name in ("_slot_table", "qb_pack3", "qb_ll"):
        m = re.search(r"^def " + re.escape(name) + r"\(.*?(?=^def |\Z)", qh, re.S | re.M)
        assert m, name
        out.append(m.group(0).rstrip() + "\n")
    return "\n\n".join(out)


TEMPLATE = r'''# okc: problem=muse_bf16_proj
"""probe_qb (agent_m32): qkv m = 1 / 8 / 16 with qb3 (src/m32qb3.cu: 132 CTAs, CTA c = main strip c + 1/11 of one of the
12 extra strips, streamed by a helper warp and published early as tagged FP32 LL words; one combiner CTA per extra strip
sums the pieces) vs the v102 rd picks (144 CTAs: 12 SMs run two), timed on the judge GPU. kernel_fn is plain torch;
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
CUDA_SRC = PRE + r"""@@CUDA@@"""
CPP_SRC = r"""@@CPP@@"""
SHAPES = @@SHAPES@@
PICKS = @@PICKS@@
TLC = @@TL@@
NEAR = @@NEAR@@

_OUT = []
atexit.register(lambda: print("\n".join(["[QB-END]"] + _OUT), flush=True))


def _p(line):
    _OUT.append(line)
    print(line, flush=True)


def mt_of(m):
    return 1 if m <= 8 else 2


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


def _onehot(cols, m, K, dev):
    x = torch.zeros((m, K), device=dev)
    for i, c in enumerate(cols[:m]):
        x[i, c] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
    return x.to(torch.bfloat16)


def _check(fn, wd, ucols, m, dev):
    """one-hot rows on every distinct escape column (batches of m) bitwise vs the bf16-rounded FP64 reference; judge rule
    (rel L2 <= 1e-2, rows <= 5e-2 with the 0.1 floor, probe rows <= 1e-3) on normal / outlier inputs, 3 replays each."""
    N, K = wd.shape
    out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
    nbad = 0
    gen = torch.Generator().manual_seed(7)
    for b0 in range(0, len(ucols), m):
        cs = ucols[b0:b0 + m]
        cs = cs + torch.randint(K, (m - len(cs),), generator=gen).tolist()
        x = _onehot(cs, m, K, dev)
        out.fill_(float("nan")); fn(x, out); torch.cuda.synchronize()
        r = (x.double() @ wd.t()).to(torch.bfloat16).double()
        if float((out.double() - r).abs().nan_to_num(1e30).max()) != 0.0:
            nbad += 1
    if nbad:
        return False, f"{nbad} escape batches not exact"
    worst = 0.0
    for sd, outl in ((11, False), (13, True)):
        x = _inputs(m, sd, outl, dev, K)
        ref = x.double() @ wd.t()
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
    return True, f"exact ({(len(ucols) + m - 1) // m} esc batches) relL2 {worst:.1e}"


def _probe(weights, t_start):
    dev = weights["qkv_gate"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    t0 = time.time()
    ext = load_inline("qb_probe_v1", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["qb3_run", "rd_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-DRD_NO_LEGACY",
                                         "-DRD_ER4", "-DRD_ESR=16"],
                      extra_ldflags=["-lcuda"], verbose=False)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    _p(f"[QB] {torch.cuda.get_device_name(dev)} SMs {nsm} compiled {time.time() - t0:.0f}s")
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
    w = weights["qkv_gate"].contiguous()
    N, K = w.shape
    wd = w.double()
    comp = compress_bf16(w)
    KB, S = comp["KB"], comp["S"]
    ucols = torch.unique(comp["cols"]).tolist()
    pk = None
    if nsm != 132:
        _p(f"[QB] qb3 needs 132 SMs (has {nsm}): rd only")
    else:
        try:
            pk = qb_pack3(comp)
            _p(f"[QB] qkv escapes {comp['rows'].numel()} ({len(ucols)} cols); max per main warp {pk['max_main']}/16, "
               f"per piece {pk['max_piece']}/32")
        except Exception as ex:
            _p(f"[QB] qb_pack3 failed: {str(ex)[:150]}")
    ll = qb_ll(MT=2, device=dev)
    rdc = {}

    def qb_fn(m, c, dbg=None):
        cp, xs, opt, pu = c
        d = nodbg if dbg is None else dbg
        return lambda x, out: ext.qb3_run(pk["stream"], x, out, pk["esc"], pk["escx"], ll, comp["base"], 132, 11, mt_of(m), cp, xs, opt, d, pu)

    def rd_fn(m):
        MT, ST, WK, CS, code = PICKS[m]
        KU = KB // CS // WK
        if (WK, CS) not in rdc:
            un = comp["units"].view(S, CS, WK, KU, 1536).permute(3, 0, 1, 2, 4).reshape(KU, S * CS * WK, 1536).contiguous()
            esc = plan_rd_ve(S, KB, WK, CS, comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu(), 1).to(dev)
            rdc[(WK, CS)] = (un, esc)
        un, esc = rdc[(WK, CS)]
        return lambda x, out: ext.rd_run(un, x, out, esc, KB, comp["base"], MT, ST, WK, CS, 1, code)

    # exactness: every config on every escape column; then all exact configs as graphs, interleaved replays
    ok_cfg = {}
    for m, cl in SHAPES:
        for c in [None] + cl:
            if c is not None and (pk is None or c[2] & 3):
                continue
            nm = "rd" + str(PICKS[m]) if c is None else f"qb3{c}"
            try:
                ok, msg = _check(rd_fn(m) if c is None else qb_fn(m, c), wd, ucols, m, dev)
            except Exception as ex:
                ok, msg = False, str(ex)[:120]
            ok_cfg[(m, c)] = ok
            _p(f"[QB] check m={m} {nm}: {'OK' if ok else 'FAIL'} {msg}")
    for m, c in NEAR:
        if pk is None or time.time() - t_start > 150:
            break
        try:
            ok, msg = _check(qb_fn(m, c), wd, ucols, m, dev)
        except Exception as ex:
            ok, msg = False, str(ex)[:120]
        _p(f"[QB] check near m={m} qb3{c}: {'OK' if ok else 'FAIL'} {msg}")
    if pk is not None:
        gl, keep = [], []
        for m, cl in SHAPES:
            for c in cl:
                if c[2] & 3 or not ok_cfg.get((m, c)):
                    continue
                x = _onehot(ucols[(7 * m + c[3]) % len(ucols):][:m] + ucols[:m], m, K, dev)
                out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
                r = (x.double() @ wd.t()).to(torch.bfloat16).double()
                keep.extend([x, out])
                gl.append((out, r, _graph(lambda f=qb_fn(m, c), x=x, out=out: f(x, out))))
        bad = 0
        for it in range(10):
            for out, r, g in (gl if it % 2 == 0 else gl[::-1]):
                out.fill_(float("nan")); g.replay(); torch.cuda.synchronize()
                bad += float((out.double() - r).abs().nan_to_num(1e30).max()) != 0.0
        _p(f"[QB] graph replays: {len(gl)} graphs x 10 interleaved, {bad} not exact")
        del gl, keep
    _p(f"[QB] checks done {time.time() - t_start:.0f}s")
    # timing per m (t = graph - gfix)
    for m, cl in SHAPES:
        if time.time() - t_start > 210:
            _p(f"[QB] time budget: skipping m={m}")
            continue
        named, keep = [], []
        for c in [None] + cl:
            if c is not None and (pk is None or not (c[2] & 3 or ok_cfg.get((m, c)))):
                continue
            if c is None and not ok_cfg.get((m, None)):
                continue
            f = rd_fn(m) if c is None else qb_fn(m, c)
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
            keep.extend([x, out])
            nm = f"rd{PICKS[m]}" if c is None else f"qb3{c}" + (" DIAG" if c[2] & 3 else "")
            named.append((nm, _graph(lambda f=f, x=x, out=out: f(x, out))))
        gs = [g for _, g in named] + [gfix]
        tg(gs, 5)
        res = [tg(gs, RN) for _ in range(RR)]
        tf = statistics.median(r[-1] for r in res)
        rows = []
        for i, (nm, _) in enumerate(named):
            v = [r[i] - r[-1] for r in res]
            rows.append((statistics.median(v), min(v), max(v), nm))
        base = [t for t, _, _, nm in rows if nm.startswith("rd")]
        _p(f"[QB] == qkv m={m} (gfix {tf:.2f}; t = graph - gfix, median of {RR} x {RN} [min..max]; d = t - rd)")
        for t, a, b, nm in sorted(rows):
            _p(f"[QB] {t:6.2f} [{a:6.2f}..{b:6.2f}] d {t - base[0] if base else 0.0:+.2f} {nm}")
        del named, gs, keep
    # timelines (globaltimer per CTA, us from the first CTA start: min/median/max over CTAs, median of 9 replays)
    for m, c in TLC:
        if pk is None or time.time() - t_start > 240 or not ok_cfg.get((m, c)):
            continue
        try:
            dbg = torch.zeros(132 * 16, dtype=torch.int64, device=dev)
            f = qb_fn(m, c, dbg)
            x = _inputs(m, 3, False, dev, K)
            out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
            g = _graph(lambda: f(x, out))
            vals, rnds = [], []
            for _ in range(9):
                dbg.zero_(); FL.sum(); g.replay(); torch.cuda.synchronize()
                a_ = dbg.view(132, 16).double()
                rnds.append(a_[:, 7].clone())
                vals.append(torch.where(a_ > 0, (a_ - a_[:, 0].min()) / 1e3, torch.full_like(a_, float("nan"))))
            v = torch.stack(vals).nanmedian(dim=0).values
            sms = len(set(int(s_) for s_ in dbg.view(132, 16)[:, 5].tolist()))
            comb = torch.tensor([i % 11 == 10 for i in range(132)], device=dev)

            def st3(k, sel=None):
                col = v[:, k] if sel is None else v[sel, k]
                col = col[~torch.isnan(col)]
                return "-" if col.numel() == 0 else f"{float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
            rc = torch.stack(rnds)[:, comb]
            _p(f"[QB] TL m={m} qb3{c} SMs {sms}: unit0 {st3(1)} | piece {st3(4)} | publish {st3(6, ~comb)} | r1 {st3(9, comb)} | "
               f"polled {st3(10, comb)} | combined {st3(6, comb)} (rounds {int(rc.max())}) | loop {st3(2)} | end {st3(3)}")
            del g
        except Exception as ex:
            _p(f"[QB] TL m={m} failed: {str(ex)[:120]}")
    _p(f"[QB] done {time.time() - t_start:.0f}s")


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
        _p(f"[QB] probe failed: {str(e)[:300]}")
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
    out = sys.argv[1] if len(sys.argv) > 1 else HERE + '/probe_qb.py'
    src = (TEMPLATE.replace('@@CUDA@@', cuda_source()).replace('@@CPP@@', CPP).replace('@@SHAPES@@', repr(SHAPES))
           .replace('@@PICKS@@', repr(PICKS)).replace('@@TL@@', repr(TL)).replace('@@NEAR@@', repr(NEAR))
           .replace('@@HOST@@', host_helpers()))
    open(out, 'w').write(src)
    print('wrote', out, len(src))
