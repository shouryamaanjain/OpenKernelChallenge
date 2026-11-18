#!/usr/bin/env python3
"""Cold-cache ladder report from judge_shape_repro.sh COLD=1 lists (sets, not comm: the lists are sorted in the
container's locale). At ready: the sglang JIT modules, F1's (rms_norm_torch_order) variants and our Triton qk-norm
variants present. Per rung: files new since the previous list, the sglang JIT modules among them (every module under
.cache/sglang/jit), the Triton kernels among them by name (ours: _qk_rms_norm_fwd_kernel).
    cold_report.py LOGDIR"""
import os
import re
import sys

d = sys.argv[1]
OURS_TRITON = ("_qk_rms_norm_fwd_kernel",)  # the Triton op of our muse_spark_qk_norm_rope_store.py (V9 warms it)


def load(name):
    p = os.path.join(d, f"cache-{name}.txt")
    return set(open(p).read().split()) if os.path.exists(p) else None


def jit_modules(files):
    return sorted({m.group(1) for f in files for m in [re.search(r"/sglang/jit/[^/]+/([^/]+)/", f)] if m})


def triton_kernels(files):
    return sorted({os.path.basename(f).rsplit(".", 1)[0] for f in files if "/triton/" in f and f.endswith(".cubin")})


def triton_variants(files, name):
    return len({f.split("/")[-2] for f in files if "/triton/" in f and f.endswith(f"/{name}.cubin")})


ready = load("ready")
mods = jit_modules(ready)
print(f"at ready: {len(ready)} files; {len(mods)} sglang JIT modules: {' '.join(m.replace('sgl_kernel_jit_', '') for m in mods)}")
print(f"at ready: F1 variants {[m.replace('sgl_kernel_jit_muse_spark_rms_norm_torch_order_', '') for m in mods if 'rms_norm_torch_order' in m]}; "
      f"qk-norm Triton variants {triton_variants(ready, '_qk_rms_norm_fwd_kernel')}")
prev, ok = ready, True
for rung in ("c1", "c4"):
    cur = load(rung)
    if cur is None:
        print(f"rung {rung}: no list")
        ok = False
        continue
    new = cur - prev
    jit = jit_modules(new)
    tri = triton_kernels(new)
    ours_tri = [k for k in tri if k.startswith(OURS_TRITON)]
    print(f"rung {rung}: {len(new)} new files; new sglang JIT modules {len(jit)} {jit}; new Triton cubins {len(tri)} "
          f"{tri}; of ours (qk-norm Triton) {len(ours_tri)} ({triton_variants(new, '_qk_rms_norm_fwd_kernel')} variants)")
    ok &= not jit and not ours_tri
    prev = cur
print(f"NOTHING OF OURS BUILT WHILE SERVING: {ok}")
