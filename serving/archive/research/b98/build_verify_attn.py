"""Build (JIT compile + load) snap-PL9q11a's verify-attention kernel, for the wgmma hazard check of that build.
Run inside okc-serve with PYTHONPATH=/work/serving/rig/shim:/work/serving/snap-PL9q11a/python."""
import glob
import os
import time

t0 = time.time()
from sglang.kernels.ops.attention import muse_spark_verify_attention as V  # noqa: E402

print("module:", V.__file__)
V._jit_module()
new = [p for p in glob.glob("/root/.cache/sglang/jit/sm90a/*verify_attention*/**/*.so", recursive=True) if os.path.getmtime(p) >= t0 - 5]
print("built or loaded in", round(time.time() - t0, 1), "s; new .so files:", new)
