"""H200 MoE schedule trace: out = src + a traced copy of the moe module (MOE_TRACE, item kinds in the timestamps' top
bits) run at import on synthetic judge-like routings (probe8's per-expert counts), printing per-CTA schedule summaries
(W unit start/end, consumer-done and end quantiles, A-unit pace) into the run log.
usage: python make_probe_mtr.py src.py out.py"""
import re, sys

WSTAGE = "--wstage" in sys.argv
BIG = "--big" in sys.argv
sys.argv = [a for a in sys.argv if a not in ("--wstage", "--big")]
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
m = re.search(r'\nMOE_SRC = r"""(.*?)"""\n', s, re.S)
tr = m.group(1)


def sub1(t, old, new, cnt=1):
    assert t.count(old) == cnt, (t.count(old), old[:100])
    return t.replace(old, new)


tr = sub1(tr, "#define TRACEV(slot, v) do { g_trace[blockIdx.x * 128 + (slot)] = (unsigned long long)(v); } while (0)",
          "#define TRACEV(slot, v) do { g_trace[blockIdx.x * 128 + (slot)] = (unsigned long long)(v); } while (0)\n"
          "#define TRACEK(slot, k) do { g_trace[blockIdx.x * 128 + (slot)] = (gtime() & ~7ull) | (unsigned long long)(k); } while (0)")
tr = sub1(tr, "        if (warp == 0 && lane == 0 && item < 100) TRACE(10 + item);\n        item++;\n#endif\n        n++;",
          "        if (warp == 0 && lane == 0 && item < 100) TRACEK(10 + item, d.kind);\n        item++;\n#endif\n        n++;")
tr = sub1(tr, "    post(S, part, bars_s, na++, d, nullptr, warp, lane);\n#ifdef MOE_TRACE\n    if (warp == 0 && lane == 0 && item < 100) TRACE(10 + item);",
          "    post(S, part, bars_s, na++, d, nullptr, warp, lane);\n#ifdef MOE_TRACE\n    if (warp == 0 && lane == 0 && item < 100) TRACEK(10 + item, d.kind);")
# the W-stage / W-unit trace slots (70-118) would collide with item slots 10..109: drop one or the other
if WSTAGE:
    tr = tr.replace("if (warp == 0 && lane == 0 && item < 100) TRACEK(10 + item, d.kind);", "")
    # after the W unit's epilogue (warp 0) and after its post to the reducer
    n0 = tr.count("  epilogue_w<NV>(p, S, d, acc1, d.mt + m1, lane);\n}")
    assert n0 == 1, n0
    tr = tr.replace("  epilogue_w<NV>(p, S, d, acc1, d.mt + m1, lane);\n}", "  epilogue_w<NV>(p, S, d, acc1, d.mt + m1, lane);\n#ifdef MOE_TRACE\n  if (warp == 0 && lane == 0 && S.wtr == 1) { TRACE(119); const_cast<Sched&>(S).wtr = 2; }\n#endif\n}")
    # after the first W unit's post to the reducer (consumer warp 0): slot 60
    old_post = "    post(S, part, bars_s, na++, d, nullptr, warp, lane);\n#ifdef MOE_TRACE\n"
    assert tr.count(old_post) == 1
    tr = tr.replace(old_post, "    post(S, part, bars_s, na++, d, nullptr, warp, lane);\n#ifdef MOE_TRACE\n    if (warp == 0 && lane == 0 && !seen1w) { TRACE(60); seen1w = true; }\n")
    tr = tr.replace("  bool seen1 = false, seenw = false;", "  bool seen1 = false, seenw = false, seen1w = false;")
if not WSTAGE:
  tr = tr.replace("if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(70 + 2 * st);", "")
  tr = tr.replace("if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(71 + 2 * st);", "")
  tr = tr.replace("if (warp == 0 && lane == 0 && !S.wtr) { TRACE(118); const_cast<Sched&>(S).wtr = 1; }", "")
  tr = tr.replace("if (trw && warp == 0 && lane == 0) TRACEV(117, d.nv);", "")
  tr = tr.replace("if (n == 0) TRACE(110);", "")
tr = tr + r'''
torch::Tensor get_trace() {
  auto t = torch::empty({132 * 128}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_trace, sizeof(unsigned long long) * 132 * 128);
  return t;
}
void reset_trace() {
  static unsigned long long z[132 * 128];
  cudaMemcpyToSymbol(g_trace, z, sizeof(z));
}
'''
PROBE = r'''

MOE_SRC_TR = __TR__


def _moe_probe_tr():
    import statistics, time, random, os
    t_start = time.time()
    dev = "cuda"
    cpp = MOE_CPP + "\ntorch::Tensor get_trace();\nvoid reset_trace();\n"
    mod = load_inline("muse_layer_mtr_moe", cpp_sources=cpp, cuda_sources=MOE_SRC_TR, functions=["moe_forward", "get_trace", "reset_trace"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-DMOE_TRACE"], verbose=False)
    g = torch.Generator(device=dev).manual_seed(5)
    E = 32
    mw1 = torch.randint(0, 256, (E, 512, 32, 1152), dtype=torch.uint8, device=dev, generator=g)
    mw2 = torch.randint(0, 256, (E, 256, 32, 1152), dtype=torch.uint8, device=dev, generator=g)
    mw1[..., 1024:] = 0x30
    mw2[..., 1024:] = 0x30
    gs = torch.ones(E, device=dev)
    postw = torch.ones(4096, device=dev)
    inter = torch.full((SIB_MAX_M * 8 + 1, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
    zbuf = torch.full((SIB_MAX_M * 8 + 1, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
    ctrl = torch.zeros((128,), dtype=torch.int32, device=dev)
    mss = torch.zeros((SIB_MAX_M * 8,), dtype=torch.float32, device=dev)
    xp = torch.zeros(((SIB_MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=dev)
    ip = torch.zeros_like(xp)
    ls = torch.zeros((1,), dtype=torch.int32, device=dev)
    grid = torch.cuda.get_device_properties(dev).multi_processor_count
    flush = torch.ones(48 << 20, dtype=torch.float32, device=dev)
    scen = [("d32", 32, [23, 7, 5, 4, 4, 3, 2, 1, 1, 1]), ("d16", 16, [11, 5, 4, 4, 2, 2, 1]), ("v1", 8, [3, 3, 3, 2, 1, 1]), ("d1", 1, [1, 1])]
    if os.environ.get("MTR_SCEN") == "big" or __BIG__:
        scen = [("d32", 32, [23, 7, 5, 4, 4, 3, 2, 1, 1, 1]),
                ("v16", 128, [57, 22, 17, 15, 14, 13, 11, 10, 6, 5, 4, 3, 3, 2, 1, 1]),
                ("v32", 256, [103, 39, 36, 32, 26, 23, 19, 19, 10, 10, 7, 6, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1])]
    rnd = random.Random(7)
    for name, T, counts in scen:
        ids = [[None] * 8 for _ in range(T)]
        fill = [0] * T
        locs = rnd.sample(range(E), len(counts))
        for e, c in zip(locs, counts):
            toks = sorted(range(T), key=lambda t: (fill[t], rnd.random()))[:c]
            for t in toks:
                ids[t][fill[t]] = e
                fill[t] += 1
        for t in range(T):
            nl = rnd.sample(range(E, 256), 8 - fill[t])
            for k in range(fill[t], 8):
                ids[t][k] = nl[k - fill[t]]
        idt = torch.tensor(ids, dtype=torch.int32, device=dev)
        wts = torch.full((T, 8), 0.125, device=dev)
        x = (torch.randn((T, 4096), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        out = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
        logits = torch.zeros((T, 256), device=dev)
        rbias = torch.zeros(256, device=dev)
        extra = (1,) if __WBO__ else ()
        call = lambda: mod.moe_forward(x, idt, wts, ls, mw1, mw2, gs, gs, postw, inter, zbuf, out, ctrl, xp, ip, grid, 0,
                                       logits, rbias, 0, mss, *extra)
        for _ in range(3): call()
        torch.cuda.synchronize()
        runs = []
        noflush = os.environ.get("MTR_NOFLUSH") == "1"
        for r in range(5):
            mod.reset_trace()
            if not noflush: flush.sum()
            torch.cuda.synchronize()
            call(); torch.cuda.synchronize()
            runs.append(mod.get_trace().cpu().view(132, 128))
        # median run by end-to-end span
        spans = []
        for t in runs:
            st0 = int(t[:, 0][t[:, 0] > 0].min()); en = int(t[:, 7].max())
            spans.append(en - st0)
        k = sorted(range(len(runs)), key=lambda i: spans[i])[len(runs) // 2]
        t = runs[k]
        MASK = ~7
        t0 = int(t[:, 0][t[:, 0] > 0].min())
        us = lambda v: ((int(v) & MASK) - t0) / 1000.0
        print(f"MTR {name}: span {spans[k] / 1000:.1f} us (runs {' '.join(f'{x / 1000:.1f}' for x in sorted(spans))})", flush=True)
        def q(vals):
            vals = sorted(vals)
            return f"min {vals[0]:.1f} p10 {vals[len(vals) // 10]:.1f} med {vals[len(vals) // 2]:.1f} p90 {vals[9 * len(vals) // 10]:.1f} max {vals[-1]:.1f}"
        for slot, nm in ((1, "sched"), (2, "data0"), (5, "cdone"), (126, "comb0"), (127, "combbar"), (6, "combdone"), (7, "end")):
            vals = [us(t[c, slot]) for c in range(132) if int(t[c, slot]) > 0]
            if vals: print(f"MTR {name} {nm:8s}: {q(vals)}", flush=True)
        wl, apace = [], []
        nA = [0, 0]
        for c in range(132):
            prev = us(t[c, 2]) if int(t[c, 2]) > 0 else None
            for i in range(100):
                v = int(t[c, 10 + i])
                if v == 0: break
                kind = v & 7
                e = us(v)
                if kind >= 3:
                    wl.append((prev if prev is not None else -1.0, e, kind, c))
                elif kind in (1, 2):
                    nA[kind - 1] += 1
                    if prev is not None: apace.append(e - prev)
                prev = e
        wl.sort()
        print(f"MTR {name} A units: phase0 {nA[0]} phase1 {nA[1]}  A pace: {q(apace) if apace else '-'}", flush=True)
        for kind in (3, 4):
            ws = [w for w in wl if w[2] == kind]
            if ws:
                print(f"MTR {name} W{'13' if kind == 3 else '2'} units {len(ws)}: start {q([w[0] for w in ws])} | end {q([w[1] for w in ws])} | dur {q([w[1] - w[0] for w in ws])}", flush=True)
        # per-CTA load: last item end vs W content
        lasts = []
        for c in range(132):
            ends = [us(int(t[c, 10 + i])) for i in range(100) if int(t[c, 10 + i]) != 0]
            hasw = any((int(t[c, 10 + i]) & 7) >= 3 for i in range(100) if int(t[c, 10 + i]) != 0)
            if ends: lasts.append((ends[-1], hasw, c))
        lw = [x[0] for x in lasts if x[1]]; la = [x[0] for x in lasts if not x[1]]
        if __WSTAGE__ and name == "d32":
            # W-stage timeline of the first W unit of each W CTA: wait start (70+2st) / data ready (71+2st)
            rows = []
            for c in range(132):
                if int(t[c, 118]) == 0: continue
                ws_ = [us(t[c, 70 + 2 * k]) for k in range(23)]
                wr_ = [us(t[c, 71 + 2 * k]) for k in range(23)]
                waits = [wr_[k] - ws_[k] for k in range(23)]
                comp = [ws_[k + 1] - wr_[k] for k in range(22)]
                rows.append((c, ws_[0], wr_[0], sum(waits[1:]) / 22, sum(comp) / 22, us(t[c, 118]), us(t[c, 119]), us(t[c, 60])))
            for r_ in rows[:40]:
                print(f"MTR {name} wcta {r_[0]:3d}: first wait {r_[1]:.1f} ready {r_[2]:.1f} | per stage: wait {r_[3]:.2f} comp {r_[4]:.2f} us | compute end {r_[5]:.1f} epilogue end {r_[6]:.1f} posted {r_[7]:.1f}", flush=True)
        if not __WSTAGE__ and name == "d32":
            # item sequences (run-length by kind) of the CTAs holding W units, and of 4 A-only CTAs
            def seq(c):
                out, cur, cnt, last = [], None, 0, 0.0
                for i in range(100):
                    v = int(t[c, 10 + i])
                    if v == 0: break
                    kd = v & 7
                    if kd != cur and cur is not None:
                        out.append(f"{'AW'[cur >= 3]}{cur}x{cnt}@{last:.0f}")
                        cnt = 0
                    cur = kd; cnt += 1; last = us(v)
                if cur is not None: out.append(f"{'AW'[cur >= 3]}{cur}x{cnt}@{last:.0f}")
                return " ".join(out)
            wc = sorted({w[3] for w in wl})
            for c in wc[:20]:
                print(f"MTR {name} cta {c:3d}: d0 {us(t[c, 2]):.0f} " + seq(c), flush=True)
            for c in [x for x in range(132) if x not in wc][:4]:
                print(f"MTR {name} cta {c:3d} (A): d0 {us(t[c, 2]):.0f} " + seq(c), flush=True)
        if lw: print(f"MTR {name} last item end, CTAs with W: {q(lw)}", flush=True)
        if la: print(f"MTR {name} last item end, A-only CTAs: {q(la)}", flush=True)
    print(f"MTR done in {time.time() - t_start:.0f}s", flush=True)


try:
    _moe_probe_tr()
except Exception as _e:
    import traceback
    print("MTR failed:", repr(_e), traceback.format_exc()[-1500:], flush=True)
'''
PROBE = PROBE.replace("__TR__", 'r"""' + tr + '"""').replace("__WSTAGE__", str(WSTAGE)).replace("__BIG__", str(BIG)).replace("__WBO__", str("int64_t wbo" in s))
s = re.sub(r'"muse_layer_v(\d+)(_attn|_moe|_pj)?"', lambda mm: f'"muse_layer_v{mm.group(1)}mtr{mm.group(2) or ""}"', s)
s = s.rstrip("\n") + "\n" + PROBE
open(OUT, "w").write(s)
print("wrote", OUT)
