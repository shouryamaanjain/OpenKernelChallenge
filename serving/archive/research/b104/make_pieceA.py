#!/usr/bin/env python3
"""Write pieceA.diff (F1 + its load-time warm-up, before prose trims) against a PL9q11 tree.
    make_pieceA.py PL9Q11_TREE OUT.diff
F1 = snap-V6's two new files + snap-V6's edits of kernels/ops/layernorm/__init__.py and muse_spark_layers.py (the
V7 -> V6 hunks; V7's files equal PL9q11's); the warm-up block from identity_check_q12.WARM_UP after its anchor;
then the row gate (gate_f1.py) if present."""
import os, shutil, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import identity_check_q12 as ic

S = "/home/ubuntu/okc-work/serving"
q11, out = sys.argv[1].rstrip("/"), os.path.abspath(sys.argv[2])
P = "python/sglang"
tmp = tempfile.mkdtemp(prefix="b104A")
files = ["kernels/ops/layernorm/__init__.py", "srt/layers/muse_spark/muse_spark_layers.py", ic.WARM_FILE]
for f in files:
    for side in ("a", "b"):
        os.makedirs(os.path.dirname(f"{tmp}/{side}/{P}/{f}"), exist_ok=True)
        shutil.copy(f"{q11}/{P}/{f}", f"{tmp}/{side}/{P}/{f}")
for f in ("kernels/ops/layernorm/__init__.py", "srt/layers/muse_spark/muse_spark_layers.py"):
    assert open(f"{S}/snap-V7/{P}/{f}").read() == open(f"{q11}/{P}/{f}").read(), f
    shutil.copy(f"{S}/snap-V6/{P}/{f}", f"{tmp}/b/{P}/{f}")
for f in ic.NEW_FILES:
    os.makedirs(os.path.dirname(f"{tmp}/b/{P}/{f}"), exist_ok=True)
    shutil.copy(f"{S}/snap-V6/{P}/{f}", f"{tmp}/b/{P}/{f}")
t = open(f"{tmp}/b/{P}/{ic.WARM_FILE}").read()
assert t.count(ic.WARM_ANCHOR) == 1
open(f"{tmp}/b/{P}/{ic.WARM_FILE}", "w").write(t.replace(ic.WARM_ANCHOR, ic.WARM_ANCHOR + ic.WARM_UP))
gate = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate_f1.py")
if os.path.exists(gate):
    subprocess.run([sys.executable, gate, f"{tmp}/b"], check=True)
r = subprocess.run(["diff", "-ruN", "a", "b"], cwd=tmp, capture_output=True, text=True)
open(out, "w").write(r.stdout)
print(f"wrote {out}: {len(r.stdout)} B")
