"""Build an H200 in-job A/B probe restricted to chosen shapes, freeing room by dropping the PX source (no T >= 128 shape
may be timed: PX = 0 falls back to cuBLAS there).
usage: python3 dev/mk_probe_px0.py SRC.py OUT.py 'VARIANTS' 'SHAPES' [REPS] [MOEX_PRE] [MOEPRE_B]
  VARIANTS: python list of (label, {global: value}); SHAPES: python list like [("verify 1", 1, 8)]
  MOEX_PRE: tuple of extra _MOEX values to prebuild in prepare (default ()); MOEPRE_B: tuple of buckets for them (default (8, 16))"""
import ast, subprocess, sys

src, out, variants, shapes = sys.argv[1:5]
reps = sys.argv[5] if len(sys.argv) > 5 else "300"
pre = sys.argv[6] if len(sys.argv) > 6 else "()"
preb = sys.argv[7] if len(sys.argv) > 7 else "(8, 16)"
import re
t = re.sub(r'"muse_layer_v375_attn_[a-z0-9_]+"', '"muse_layer_v375_attn"', open(src).read()).replace('"muse_layer_v338_lv_fxs"', '"muse_layer_v338_lv"')
tmp = out + ".src.py"
open(tmp, "w").write(t)
subprocess.run([sys.executable, "dev/make_ab288.py", tmp, out, reps, "0", "{}", variants, pre], check=True)
s = open(out).read()
old = '    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),\n              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]'
assert s.count(old) == 1
s = s.replace(old, "    shapes = " + repr(ast.literal_eval(shapes)))
a = s.index('PX_SRC = r"""') + len('PX_SRC = r"""'); b = s.index('"""', a)
s = s[:a] + s[b:]
old_px = '\n_PX = int(os.environ.get("MUSE_PX", "3"))\n'
assert s.count(old_px) == 1
s = s.replace(old_px, "\n_PX = 0   # probe-only: no T >= 128 shapes here (PX source dropped to fit 1 MB)\n")
old_pre = """        for b in (0, 8, 16, 32):
            key = (bool(v), tuple(_moe_flags(b, v, x)))"""
if s.count(old_pre) == 1:
    s = s.replace(old_pre, """        for b in %s:
            key = (bool(v), tuple(_moe_flags(b, v, x)))""" % (preb,))
compile(s, out, "exec")
open(out, "w").write(s)
n = len(s.encode())
assert n < 1_000_000, n
print(out, n, "bytes")
