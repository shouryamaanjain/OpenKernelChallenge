"""harness/run.py with judge-like routing: weights use router_seed MUSE_RS (default: a seed whose per-load
local routing is close to the median over random seeds). Same flags as harness/run.py."""
import os, sys
sys.path.insert(0, "/work/harness")
import run as H
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
_orig_load = H.load_module
def load_module(path, name):
    mod = _orig_load(path, name)
    if name == "reference" and hasattr(mod, "generate_weights"):
        g = mod.generate_weights
        def gw(seed, device="cuda", router_seed=None):
            return g(seed, device=device, router_seed=RS if router_seed is None else router_seed)
        mod.generate_weights = gw
    return mod
H.load_module = load_module
if __name__ == "__main__":
    H.main()
