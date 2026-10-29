"""Per-CTA kernel timelines (dev/build_stamps.py build, optionally + dev/ph/build_ph.py) for several knob settings in
one process (same compiled modules). usage: tl_knobs.py build.py idx[,idx] 'K=v,K=v;K=v;...'  (';' separates configs,
'' = defaults). Per config and case: median over PH_REP cold-L2 replays of each kernel's entry / exit quantiles
(us after the layer's first CTA entry) and the layer end."""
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
buf = torch.zeros(65536 * 4, dtype=torch.int64)
NREP = int(os.environ.get("PH_REP", "7"))
NAMES = {"pj": ["qkv pj"], "uk": ["qkv rd/wq"], "at": ["attn", "attn8g", "attn8g3", "attn8q"],
         "mn": ["wgemm", "wgemmc", "bnd4", "moeprep", "bnd5", "opk", "mpabs"], "m8": ["moe8", "moe8c"], "mo": ["moe(sib)"]}


def mods():
    out = [("uk", M._uk_mod()), ("at", M._attn_mod()), ("mn", M._load())]
    if hasattr(M, "_proj_mod"):
        out.append(("pj", M._proj_mod()))
    for k, b in list(M._moe_builds.items()):
        out.append(("mo", b))
    for k, b in list(M._m8_builds.items()):
        out.append(("m8", b))
    return out


def read_all():
    ev = []
    for p, mod in mods():
        fn = getattr(mod, p + "_events", None)
        if fn is None:
            continue
        fn(buf)
        v = buf.view(65536, 4)
        n = int((v[:, 0] > 0).sum())
        for i in range(n):
            t0, t1, kid, cta = (int(x) for x in v[i].tolist())
            ev.append((p, kid, cta, t0, t1))
    return ev


def launches(ev):
    t0 = min(e[3] for e in ev)
    groups = {}
    for p, kid, cta, a, b in ev:
        groups.setdefault((p, kid), []).append((a - t0, b - t0, cta))
    out = []
    for (p, kid), lst in groups.items():
        lst.sort()
        cur = [lst[0]]
        for e in lst[1:]:
            if e[0] - cur[-1][0] > 3000 and e[0] > max(x[1] for x in cur):
                out.append((p, kid, cur)); cur = [e]
            else:
                cur.append(e)
        out.append((p, kid, cur))
    out.sort(key=lambda L: min(x[0] for x in L[2]))
    return out


configs = [c for c in sys.argv[3].split(";")]
defaults = {}
for ci, cfg in enumerate(configs):
    for k, v in defaults.items():
        setattr(M, k, v)
    for kv in [x for x in (cfg.split("&") if "&" in cfg else cfg.split(",")) if x.strip()]:
        k, v = kv.split("=", 1)
        k = k.strip()
        if k not in defaults:
            defaults[k] = getattr(M, k)
        setattr(M, k, eval(v))
    for idx in [int(x) for x in sys.argv[2].split(",")]:
        case = cases[idx]
        data = gen(ref, case, weights, seed=case.get("seed", 1))
        T = case["batch"] * case.get("q_len", 1)
        rows = {}
        ends = []
        with gpu_lock():
            g, _ = capture(impl, data)
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            read_all()
            for r in range(NREP):
                flush_l2(); g.replay(); torch.cuda.synchronize()
                L = launches(read_all())
                ends.append(max(max(x[1] for x in l[2]) for l in L) / 1e3)
                for j, (p, kid, lst) in enumerate(L):
                    en = sorted(x[0] / 1e3 for x in lst); ex = sorted(x[1] / 1e3 for x in lst)
                    n = len(lst)
                    q = lambda v, f: v[min(n - 1, int(f * n))]
                    rows.setdefault(j, []).append((NAMES[p][min(kid, len(NAMES[p]) - 1)], n, q(en, 0), q(en, .5), q(en, 1), q(ex, 0), q(ex, .5), q(ex, 1)))
        print(f"== [{cfg or 'defaults'}] {case['load']} {case['layer']} (T {T}): layer end med {sorted(ends)[len(ends) // 2]:.2f} us", flush=True)
        for j in sorted(rows):
            lst = rows[j]
            nm, n = lst[0][0], lst[0][1]
            med = [sorted(x[i] for x in lst)[len(lst) // 2] for i in range(2, 8)]
            print(f"  {nm:10s} {n:4d} | entry {med[0]:7.2f} {med[1]:7.2f} {med[2]:7.2f} | exit {med[3]:7.2f} {med[4]:7.2f} {med[5]:7.2f}", flush=True)
