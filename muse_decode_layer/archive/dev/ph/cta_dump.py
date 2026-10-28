"""Per-CTA (entry, exit) of one kernel kind across replays (stamped build): kernel given as module prefix + kid
(e.g. m8 0 = moe8, mo 0 = sibling moe, mn 1 = wgemmc). Prints, per replay, CTA index, entry, exit (us after the
layer's first CTA entry) sorted by exit, plus the entry/exit rank correlation. usage: cta_dump.py build.py idx p kid [knobs]"""
import os, sys, json
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, gpu_lock, load_module  # noqa
import torch
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
_g = ref.generate_weights
ref.generate_weights = lambda seed, device="cuda", router_seed=None: _g(seed, device=device, router_seed=7566792160692502263)
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
M = impl.mod
idx, P, KID = int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
for kv in [x for x in (sys.argv[5] if len(sys.argv) > 5 else "").split(",") if x.strip()]:
    k, v = kv.split("="); setattr(M, k.strip(), int(v))
buf = torch.zeros(65536 * 4, dtype=torch.int64)
mods = {"uk": [M._uk_mod()], "at": [M._attn_mod()], "mn": [M._load()], "mo": list(M._moe_builds.values()), "m8": list(M._m8_builds.values())}


def read(p):
    ev = []
    for mod in (list(M._moe_builds.values()) if p == "mo" else list(M._m8_builds.values()) if p == "m8" else mods[p]):
        fn = getattr(mod, p + "_events", None)
        if fn is None:
            continue
        fn(buf)
        v = buf.view(65536, 4)
        n = int((v[:, 0] > 0).sum())
        ev += [tuple(int(x) for x in v[i].tolist()) for i in range(n)]
    return ev


case = cases[idx]
data = gen(ref, case, weights, seed=case.get("seed", 1))
with gpu_lock():
    g, _ = capture(impl, data)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    for p in mods:
        read(p)
    for r in range(3):
        flush_l2(); g.replay(); torch.cuda.synchronize()
        allev = {p: read(p) for p in mods}
        t0 = min(e[0] for p in allev for e in allev[p])
        ev = [e for e in allev[P] if e[2] == KID]
        ev.sort(key=lambda e: e[1])
        print(f"== replay {r}: {len(ev)} CTAs of {P}/{KID}")
        rows = [(e[3], (e[0] - t0) / 1e3, (e[1] - t0) / 1e3) for e in ev]
        for cta, a, b in rows[:6] + [("...", 0, 0)] + rows[-12:]:
            print(f"   cta {cta} entry {a:7.2f} exit {b:7.2f}" if cta != "..." else "   ...")
        import statistics
        ea = [x[1] for x in rows]; eb = [x[2] for x in rows]
        ra = {i: k for k, i in enumerate(sorted(range(len(ea)), key=lambda i: ea[i]))}
        rb = {i: k for k, i in enumerate(sorted(range(len(eb)), key=lambda i: eb[i]))}
        n = len(ea)
        d2 = sum((ra[i] - rb[i]) ** 2 for i in range(n))
        print(f"   spearman(entry, exit) = {1 - 6 * d2 / (n * (n * n - 1)):.2f}; exit-entry med {statistics.median([b - a for a, b in zip(ea, eb)]):.2f}")
