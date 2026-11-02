# Copy of a built submission with qkv m=1 / 8 restricted to MX twins and the unpooler slice to (1,2,32,1) (forced, so a
# nearby-shape audit on the H100 exercises those routes); for local audits only.
import sys, ast
SRC, DST = sys.argv[1], sys.argv[2]
src = open(SRC).read()
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
for key in (('qkv_gate', 1), ('qkv_gate', 8)):
    cd[key] = [c for c in cd[key] if c[0] == 'rd' and len(c) > 5 and (c[5] >> 58) & 1][:2]
for key in (('unpooler', 1), ('unpooler', 8)):
    cd[key] = [c for c in cd[key] if c[0] == 'rd' and tuple(c[1:5]) == (1, 2, 32, 1)][:2]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
open(DST, 'w').write(src)
print(DST, {k: cd[k] for k in (('qkv_gate', 1), ('qkv_gate', 8), ('unpooler', 1), ('unpooler', 8))})
