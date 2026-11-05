"""In-layer MoE knob VALUE sweep on the decode session's sub_final62d.py (read-only; their JIT names, no source change,
so their cached builds are reused). Judge-like routing (dev.run_judge), per seed: one CUDA graph per variant on the
same inputs, round-robin replays with a cold L2 (256 MB flush) before each; per-variant median vs the base median.
usage: python scratch/layer_knobsweep.py FAMILY [seeds] [reps] [layers]   FAMILY = A | M8 | X ; layers = s | f | sf"""
import os, sys, json, importlib.util, fcntl, statistics, time
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
fam = sys.argv[1]
nseed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 40
lays = {"s": ["sliding"], "f": ["full"], "sf": ["sliding", "full"]}[sys.argv[4] if len(sys.argv) > 4 else "sf"]
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
spec = importlib.util.spec_from_file_location("lay", os.environ.get("LAYER", "/work/muse_decode_layer/sub_final62d.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
RR0 = L._MOERR
rr = lambda dq=6, wa=1: (dq << 8) | (wa << 16)
assert RR0 == rr(), RR0
TA, TB = L._XRTC[0]
DA, DB = L._XRTC_DEF
E2A, E2B = L._XRTC.get(2, L._XRTC_DEF)   # the table bucket 2 (T 97-192) actually uses
E3A, E3B = L._XRTC.get(3, L._XRTC_DEF)   # bucket 3 (T > 192)
sh = lambda t, d: tuple(max(1, min(255, c + d)) for c in t)
VAR = {
    "A": (["verify 1", "decode 16"], [
        ("base", {}), ("nul", {}),
        ("dqpc4", {"_MOERR": rr(4)}), ("dqpc5", {"_MOERR": rr(5)}), ("dqpc7", {"_MOERR": rr(7)}), ("dqpc8", {"_MOERR": rr(8)}),
        ("wadapt0", {"_MOERR": rr(6, 0)}),
        ("dq1_0", {"_MOEDQ1": 0}), ("dq1_1", {"_MOEDQ1": 1}),
        ("dq1pc2", {"_MOEDQ1PC": 2}), ("dq1pc3", {"_MOEDQ1PC": 3}),
        ("d3off", {"_MOED3": 0}),
        ("mp256_0", {"_MP256": 0}), ("mp256_9", {"_MP256": 9}), ("mp256_17", {"_MP256": 17}),
        ("mpetrigs1", {"_MPETRIGS": 1}),
        ("grid128", {"@grid": 128}), ("grid120", {"@grid": 120}),
    ]),
    "AG": (["verify 1", "decode 16"], [
        ("base", {}), ("nul", {}), ("grid132p", {"@grid": 132}), ("grid128", {"@grid": 128}), ("grid124", {"@grid": 124}),
        ("grid130", {"@grid": 130}), ("grid126", {"@grid": 126}),
    ]),
    "XF": (["decode 32"], [
        ("base", {}), ("nul", {}),
        ("ta-12", {"@xrtc": (sh(TA, -12), TB)}), ("ta-6", {"@xrtc": (sh(TA, -6), TB)}), ("ta-20", {"@xrtc": (sh(TA, -20), TB)}),
        ("ab-12", {"@xrtc": (sh(TA, -12), sh(TB, -12))}), ("xrtcdef", {"@xrtc": L._XRTC_DEF}),
    ]),
    "XC": (["decode 32"], [
        ("base", {}), ("nul", {}),
        ("ta-20", {"@xrtc": (sh(TA, -20), TB)}), ("ta-12", {"@xrtc": (sh(TA, -12), TB)}),
    ]),
    "XD": (["decode 32"], [
        ("base", {}), ("nul", {}),
        ("ta-16", {"@xrtc": (sh(TA, -16), TB)}), ("ta-20", {"@xrtc": (sh(TA, -20), TB)}), ("ta-24", {"@xrtc": (sh(TA, -24), TB)}),
    ]),
    "XV": (["verify 16", "verify 32"], [
        ("base", {}), ("nul", {}),
        ("ta-12", {"@xrtc:2": (sh(DA, -12), DB), "@xrtc:3": (sh(DA, -12), DB)}),
        ("ta+12", {"@xrtc:2": (sh(DA, 12), DB), "@xrtc:3": (sh(DA, 12), DB)}),
        ("tb-12", {"@xrtc:2": (DA, sh(DB, -12)), "@xrtc:3": (DA, sh(DB, -12))}),
        ("tb+12", {"@xrtc:2": (DA, sh(DB, 12)), "@xrtc:3": (DA, sh(DB, 12))}),
        ("ta-24", {"@xrtc:2": (sh(DA, -24), DB), "@xrtc:3": (sh(DA, -24), DB)}),
    ]),
    "XV2": (["verify 16"], [
        ("base", {}), ("nul", {}),
        ("ta-12", {"@xrtc:2": (sh(E2A, -12), E2B)}), ("ta-16", {"@xrtc:2": (sh(E2A, -16), E2B)}),
        ("ta-20", {"@xrtc:2": (sh(E2A, -20), E2B)}), ("ta-24", {"@xrtc:2": (sh(E2A, -24), E2B)}),
    ]),
    "XV3": (["verify 32"], [
        ("base", {}), ("nul", {}),
        ("ta-12", {"@xrtc:3": (sh(E3A, -12), E3B)}), ("ta-16", {"@xrtc:3": (sh(E3A, -16), E3B)}),
        ("ta-20", {"@xrtc:3": (sh(E3A, -20), E3B)}), ("ta-24", {"@xrtc:3": (sh(E3A, -24), E3B)}),
    ]),
    "X0": (["decode 32"], [
        ("base", {}), ("nul", {}),
        ("ta+4", {"@xrtc": (sh(TA, 4), TB)}), ("ta-4", {"@xrtc": (sh(TA, -4), TB)}),
        ("ta-8", {"@xrtc": (sh(TA, -8), TB)}), ("ta-12", {"@xrtc": (sh(TA, -12), TB)}),
    ]),
    "XL": (["verify 32"], [
        ("base", {}), ("nul", {}), ("lfk0", {"_LFK": 0}),
    ]),
    "XB0": (["decode 32"], [
        ("base", {}), ("nul", {}),
        ("tb-12", {"@xrtc": (TA, sh(TB, -12))}), ("tb-20", {"@xrtc": (TA, sh(TB, -20))}), ("tb+12", {"@xrtc": (TA, sh(TB, 12))}),
    ]),
    "XB2": (["verify 16"], [
        ("base", {}), ("nul", {}),
        ("tb-12", {"@xrtc:2": (E2A, sh(E2B, -12))}), ("tb-20", {"@xrtc:2": (E2A, sh(E2B, -20))}),
        ("tb+12", {"@xrtc:2": (E2A, sh(E2B, 12))}), ("ta-4", {"@xrtc:2": (sh(E2A, -4), E2B)}),
    ]),
    "XB2C": (["verify 16"], [
        ("base", {}), ("nul", {}), ("nul2", {}),
        ("tb+12", {"@xrtc:2": (E2A, sh(E2B, 12))}), ("tb-12", {"@xrtc:2": (E2A, sh(E2B, -12))}),
    ]),
    "M8": (["decode 1"], [
        ("base", {}), ("nul", {}),
        ("cdry0", {"_M8CDRY": 0}), ("cdry1", {"_M8CDRY": 1}),
        ("fastr0", {"_M8FASTR": 0}), ("dryr1", {"_M8DRYR": 1}), ("cxb0", {"_M8CXB": 0}), ("xb0", {"_M8XB": 0}),
        ("front0", {"_M8FRONT": 0}), ("mpetrig0", {"_MPETRIG": 0}), ("m8fr0", {"_M8FR": 0}),
    ]),
    "X": (["decode 32"], [
        ("base", {}), ("nul", {}),
        ("efin17", {"_XEFIN_MINT": 17}),
        ("ta-12", {"@xrtc": (sh(TA, -12), TB)}), ("ta+12", {"@xrtc": (sh(TA, 12), TB)}),
        ("tb-12", {"@xrtc": (TA, sh(TB, -12))}), ("tb+12", {"@xrtc": (TA, sh(TB, 12))}),
        ("ab-12", {"@xrtc": (sh(TA, -12), sh(TB, -12))}), ("ab+12", {"@xrtc": (sh(TA, 12), sh(TB, 12))}),
        ("xrtcdef", {"@xrtc": L._XRTC_DEF}),
        ("mp256_0", {"_MP256": 0}), ("mpetrigs1", {"_MPETRIGS": 1}),
    ]),
}[fam]
loads, variants = VAR
EXC = set(x for x in os.environ.get("EXCLUDE", "").split(",") if x)
variants = [(n, kv) for n, kv in variants if n not in EXC]
import threading
WD = {"t": None, "what": ""}


def _wd():
    while True:
        time.sleep(1)
        if WD["t"] is not None and time.time() - WD["t"] > 25:
            print("HANG in %s (> 25 s), exiting" % WD["what"], flush=True)
            os._exit(3)


threading.Thread(target=_wd, daemon=True).start()
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
t0 = time.time()
st = L.prepare(w)
ASCR = ("minter", "mzbuf", "mctrl", "mxp", "mip", "mprevr", "mss")
st0 = {k: st[k].clone() for k in ASCR}   # the A path's cross-CTA scratch right after prepare
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
xr0 = dict(L._XRTC)


def apply(kv, stv):
    old = {}
    for k, v in kv.items():
        if k == "@grid":
            continue
        if k == "@xrtc":
            old[k] = dict(L._XRTC); L._XRTC = {**L._XRTC, 0: v}
            continue
        if k.startswith("@xrtc:"):
            old["@xrtc"] = dict(L._XRTC); L._XRTC = {**L._XRTC, int(k[6:]): v}
            continue
        old[k] = getattr(L, k); setattr(L, k, v)
    return old


def restore(old):
    for k, v in old.items():
        if k == "@xrtc":
            L._XRTC = v
        else:
            setattr(L, k, v)


summary = []
for c in cases:
    if c["load"] not in loads or c["layer"] not in lays:
        continue
    per = {n: [] for n, _ in variants}
    for k in range(nseed):
        cc = {kk: v for kk, v in c.items() if kk not in ("load", "weight", "repeats")}
        data = H.gen(ref, {**cc, "seed": c["seed"] + 977 * k}, w, c["seed"])
        gs = {}
        for n, kv in variants:
            stv = st
            if "@grid" in kv:  # own A-path control state: C_GEN / grid parity must not mix between grids
                stv = dict(st); stv["mgrid"] = kv["@grid"]
                for kk in ASCR:   # private copy of ALL A-path scratch: parity / flag state must not mix between grids
                    stv[kk] = st0[kk].clone()
            old = apply(kv, stv)
            WD["t"], WD["what"] = time.time(), "%s %s seed %d variant %s" % (c["load"], c["layer"], k, n)
            try:
                for _ in range(2):
                    out = L.kernel_fn(data, stv)
                torch.cuda.synchronize()
                if "@grid" in kv or n == "base":
                    print("check %s %s seed %d %s: %s" % (c["load"], c["layer"], k, n, str(H.check(ref, data, out, w))[:90]), flush=True)
                g, _ = H.capture(lambda d: L.kernel_fn(d, stv), data)
                gs[n] = g
            except Exception as e:
                print("variant %s failed: %s" % (n, str(e)[:150]), flush=True)
            finally:
                restore(old)
                WD["t"] = None
        names = [n for n, _ in variants if n in gs]
        t = {n: [] for n in names}
        WD["t"], WD["what"] = time.time(), "%s %s seed %d replays" % (c["load"], c["layer"], k)
        for r in range(reps):
            order = names if r % 2 == 0 else names[::-1]
            for n in order:
                flush.zero_()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); gs[n].replay(); e1.record(); torch.cuda.synchronize()
                t[n].append(e0.elapsed_time(e1) * 1e3)
        WD["t"] = None
        mb = statistics.median(t["base"])
        for n in names:
            per[n].append(mb - statistics.median(t[n]))
        print("%s %s seed %d base %.2f us | " % (c["load"], c["layer"], k, mb) + " ".join(
            "%s %+.2f" % (n, mb - statistics.median(t[n])) for n in names if n != "base"), flush=True)
        del gs
        torch.cuda.empty_cache()
    for n, _ in variants:
        if n == "base" or not per[n]:
            continue
        v = per[n]
        summary.append("== %s %s %-10s saved median %+.2f mean %+.2f us  [%s]" % (
            c["load"], c["layer"], n, statistics.median(v), sum(v) / len(v), " ".join("%+.2f" % x for x in v)))
print("\n".join(summary), flush=True)
print("done in %.0f s" % (time.time() - t0), flush=True)
