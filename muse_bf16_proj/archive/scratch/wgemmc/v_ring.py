# harness-only: ring depth override for the XM=1 / XM=2 instances (env RS)
import os
def patch(cu):
    S = int(os.environ.get("RS", "8"))
    for xmv in (1, 2):
        a = f"wgemmc_launch<8, 8, false, true, {xmv}>("
        assert cu.count(a) == 1, a
        cu = cu.replace(a, f"wgemmc_launch<8, {S}, false, true, {xmv}>(")
    return cu
