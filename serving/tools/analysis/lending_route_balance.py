"""Route balance across 8 ranks per 16,384-row pass and layer: before lending, after the tree's plan, and bounds."""
import sys, types
import numpy as np
sys.path.insert(0, "/work/serving/snap-W3/python")
# plan_loans is plain Python; stub the module's GPU-side imports
import importlib.util, re
src = open("/work/serving/snap-W3/python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py").read()
head = src.split("class _Scratch")[0]
head = re.sub(r"^from sglang.*$|^import torch$|^import functools$", "", head, flags=re.M)
head = head.replace("lending_ops.SPLIT_UNITS", "8").replace("lending_ops.MAX_LENT_EXPERTS", "MAXL").replace("lending_ops.MAX_BORROWED_EXPERTS", "MAXB")
def load(maxl, maxb, loans, minmoved=None, charge=None):
    ns = {"MAXL": maxl, "MAXB": maxb}
    h = head.replace("_MAX_LOANS = 8", f"_MAX_LOANS = {loans}")
    if minmoved is not None: h = h.replace("_MIN_MOVED_ROUTES = 512", f"_MIN_MOVED_ROUTES = {minmoved}")
    if charge is not None: h = h.replace("_BORROWED_CALL_ROUTES = 512", f"_BORROWED_CALL_ROUTES = {charge}")
    exec(h, ns)
    return ns
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(3)
T, R, L, G = 16384, 8, 32, 256
wins = [(int(rng.integers(0, routes.shape[0] - T)), int(rng.integers(1, 61))) for _ in range(60)]
def counts_of(s, li):
    ids = np.asarray(routes[s:s+T, li, :]).astype(np.int64)
    unit = (np.arange(T) % 8)[:, None].repeat(8, 1)
    c = np.zeros((G, 8), dtype=np.int64)
    np.add.at(c, (ids.reshape(-1), unit.reshape(-1)), 1)
    return c
cs = [counts_of(*w) for w in wins]
base = np.mean([c.sum(1).reshape(R, L).sum(1).max() / (c.sum() / R) for c in cs])
print(f"no lending: busiest / mean routes {base:.3f}")
for name, kw in (("tree's plan (W3)", dict(maxl=4, maxb=2, loans=8)),
                 ("16 loans, lend 8, host 4", dict(maxl=8, maxb=4, loans=16)),
                 ("32 loans, lend 16, host 8", dict(maxl=16, maxb=8, loans=32)),
                 ("32 loans, no charge, smallest 64", dict(maxl=16, maxb=8, loans=32, minmoved=64, charge=0)),
                 ("tree's caps, no charge, smallest 64", dict(maxl=4, maxb=2, loans=8, minmoved=64, charge=0))):
    ns = load(**kw)
    out, nl = [], []
    for c in cs:
        loans = ns["plan_loans"](c, num_ranks=R)
        load_r = c.sum(1).reshape(R, L).sum(1).astype(float)
        for ln in loans:
            load_r[ln.donor] -= ln.routes
            load_r[ln.borrower] += ln.routes
        out.append(load_r.max() / (c.sum() / R)); nl.append(len(loans))
    print(f"{name}: busiest / mean routes {np.mean(out):.3f} (x{np.mean(out)/base:.3f} of no lending), loans per layer {np.mean(nl):.1f}")
