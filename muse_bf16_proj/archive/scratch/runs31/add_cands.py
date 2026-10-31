# add_cands.py <in_sub.py> <out_sub.py> <spec.py>: append existing-kernel candidates to CANDS of a built submission
# (no new instantiations: only routes whose kernels / plans the submission already builds). spec.py defines
# ADD = {(layer, bucket): [candidate, ...]} and optionally DROP = {(layer, bucket): [candidate, ...]}.
import ast, sys
inp, outp, specf = sys.argv[1:4]
s = open(inp).read()
ns = {}
exec(open(specf).read(), ns)
k = s.index("\nCANDS = {")
e = s.index("\n}\n", k)
cd = ast.literal_eval(s[k + len("\nCANDS = "):e + 2])
for key, v in ns.get("ADD", {}).items():
    have = [tuple(c) for c in cd[key]]
    cd[key] = list(cd[key]) + [tuple(c) for c in v if tuple(c) not in have]
for key, v in ns.get("DROP", {}).items():
    dv = [tuple(c) for c in v]
    cd[key] = [c for c in cd[key] if tuple(c) not in dv]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k + 1] + "\n".join(lines) + s[e + 2:]
open(outp, "w").write(s)
print("wrote", outp, {k: len(v) for k, v in ns.get("ADD", {}).items()})
