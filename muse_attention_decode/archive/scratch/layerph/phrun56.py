"""Per-CTA kernel timeline of a stamped layer build (dev/build_stamps.py): cold-L2 graph replays of scored cases, then
per launch: CTAs, entry min / med / max, exit min / med / max in us after the layer's first CTA entry.
usage: python stamp_run.py stamped_layer.py idx[,idx...]   (cases.json benchmark indices: 0 d1s 1 d1f 2 d16s 6 v1s 7 v1f)"""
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
NAMES = {"pj": ["qkv pj"], "uk": ["qkv rd/wq"], "at": ["attn_kernel", "attn8g", "attn8g3", "attn8q", "k4", "k5", "k6", "k7", "k8", "attn WAIT-RETURNED"], "mn": ["wgemm", "wgemmc", "bnd4", "moeprep", "bnd5"],
         "m8": ["moe8", "moe8c"], "mo": ["moe(sib)"]}
buf = torch.zeros(65536 * 4, dtype=torch.int64)
phb = torch.zeros(8192 * 16, dtype=torch.int64)
PHN = {1: 'pre-wait gathers issued', 2: 'PDL wait returned', 9: 'rows staged (before csync)', 10: 'csync 1 done', 14: 'mbar_init+fence done (t NTHR-32)', 11: 'cluster_arrive done', 12: 'row loop done', 13: 'gates done', 3: 'csync 2 + patch_new done', 4: 'first tile landed', 5: 'loop+CTA merge done', 6: 'cluster_wait done', 7: 'rx landed', 8: 'arrive_last done'}


def mods(T):
    out = [("uk", M._uk_mod()), ("at", M._attn_mod()), ("mn", M._load())]
    if hasattr(M, "_proj_mod"):
        out.append(("pj", M._proj_mod()))
    for k, b in list(M._moe_builds.items()):
        out.append(("mo", b))
    for k, b in list(M._m8_builds.items()):
        out.append(("m8", b))
    return out


def read_all(T):
    ev = []
    for p, mod in mods(T):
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


for idx in [int(x) for x in sys.argv[2].split(",")]:
    case = cases[idx]
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    T = case["batch"] * case.get("q_len", 1)
    with gpu_lock():
        g, _ = capture(impl, data)
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        read_all(T)
        evs = []
        phs = []
        for _r in range(5):
            M._attn_mod().at_phases(phb)
            flush_l2(); g.replay(); torch.cuda.synchronize()
            evs.append(read_all(T))
            M._attn_mod().at_phases(phb)
            phs.append(phb.clone())
    for ev, ph in zip(evs, phs):
        t0 = min(e[3] for e in ev)
        # group by (module, kid); split launches at entry gaps > 3 us after sorting by entry
        groups = {}
        for p, kid, cta, a, b in ev:
            groups.setdefault((p, kid), []).append((a - t0, b - t0, cta))
        launches = []
        for (p, kid), lst in groups.items():
            lst.sort()
            cur = [lst[0]]
            for e in lst[1:]:
                if e[0] - cur[-1][0] > 3000 and e[0] > max(x[1] for x in cur):
                    launches.append((p, kid, cur)); cur = [e]
                else:
                    cur.append(e)
            launches.append((p, kid, cur))
        launches.sort(key=lambda L: min(x[0] for x in L[2]))
        print(f"== {case['load']} {case['layer']} (T {T})")
        for p, kid, L in launches:
            en = sorted(x[0] / 1e3 for x in L); ex = sorted(x[1] / 1e3 for x in L)
            n = len(L)
            q = lambda v, f: v[min(n - 1, int(f * n))]
            print(f"  {NAMES[p][min(kid, len(NAMES[p]) - 1)]:12s} {n:4d} CTAs | entry {q(en, 0):7.2f} {q(en, .5):7.2f} {q(en, 1):7.2f} | "
                  f"exit {q(ex, 0):7.2f} {q(ex, .5):7.2f} {q(ex, 1):7.2f}", flush=True)
        pv = ph.view(8192, 16)
        ctas = [i for i in range(8192) if int(pv[i, 2]) > 0]
        if ctas:
            cfgw = int(pv[ctas[0], 15])
            print(f"  attention phases over {len(ctas)} CTAs (K {cfgw >> 16}, C {(cfgw >> 8) & 255}, ntiles {cfgw & 255}): us after the layer's first entry (min / p50 / max)")
            for kk in PHN:
                v = sorted((int(pv[i, kk]) - t0) / 1e3 for i in ctas if int(pv[i, kk]) > 0)
                if v:
                    n2 = len(v)
                    print(f"    {kk} {PHN[kk]:24s} {v[0]:7.2f} {v[n2 // 2]:7.2f} {v[-1]:7.2f}  ({n2} CTAs)", flush=True)
