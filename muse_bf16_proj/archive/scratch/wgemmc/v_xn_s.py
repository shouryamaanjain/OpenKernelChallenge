# XN (optional, env XN=1) + MS ring-depth overrides for TN 16 / 32 (env MS16, MS32), harness only
import os, importlib.util
def _load(n):
    spec = importlib.util.spec_from_file_location(n, os.path.join(os.path.dirname(os.path.abspath(__file__)), n + ".py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def patch(cu):
    if int(os.environ.get("XN", "1")):
        cu = _load("v_xn").patch(cu)
    for tn, env in ((16, "MS16"), (32, "MS32")):
        S = int(os.environ.get(env, "10"))
        a = f"else if (TN == {tn} && ((prew >> 20) & 1)) wgemmc_launch<{tn}, 10, true>("
        assert cu.count(a) == 1, a
        cu = cu.replace(a, f"else if (TN == {tn} && ((prew >> 20) & 1)) wgemmc_launch<{tn}, {S}, true>(")
    return cu
