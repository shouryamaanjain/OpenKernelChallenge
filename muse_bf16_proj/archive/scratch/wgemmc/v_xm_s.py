# XM + ring depth override via env XMS (harness only)
import os, importlib.util
spec = importlib.util.spec_from_file_location("vxm", os.path.join(os.path.dirname(os.path.abspath(__file__)), "v_xm.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
def patch(cu):
    cu = m.patch(cu) if int(os.environ.get("XM", "1")) else cu
    S = int(os.environ.get("XMS", "8"))
    a = "if (xu_) wgemmc_launch<8, 8, false, true>("
    assert cu.count(a) == 1
    return cu.replace(a, f"if (xu_) wgemmc_launch<8, {S}, false, true>(")
