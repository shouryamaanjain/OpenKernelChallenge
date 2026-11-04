"""Build an H200 in-job A/B probe restricted to chosen shapes, freeing room by dropping moe8 (T = 1 then runs on the sibling MoE:
correct, only slower; fine for probes that do not time decode 1).
usage: python3 dev/mk_probe_v16.py SRC_STRIPPED.py OUT.py 'VARIANTS' 'SHAPES' [REPS]
  VARIANTS: python list of (label, {global: value}); SHAPES: python list like [("verify 16", 16, 8)]"""
import ast, subprocess, sys

src, out, variants, shapes = sys.argv[1:5]
reps = sys.argv[5] if len(sys.argv) > 5 else "300"
subprocess.run([sys.executable, "dev/make_ab288.py", src, out, reps, "0", "{}", variants, "()"], check=True)
s = open(out).read()
old = '    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),\n              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]'
assert s.count(old) == 1
s = s.replace(old, "    shapes = " + repr(ast.literal_eval(shapes)))
a = s.index('MOE8_SRC = r"""') + len('MOE8_SRC = r"""'); b = s.index('"""', a)
s = s[:a] + s[b:]
assert s.count("\n_MOE8 = 1\n") == 1
s = s.replace("\n_MOE8 = 1\n", "\n_MOE8 = 0   # probe-only: moe8 source dropped to fit 1 MB (T = 1 on the sibling)\n")
compile(s, out, "exec")
open(out, "w").write(s)
n = len(s.encode())
assert n < 1_000_000, n
print(out, n, "bytes")
