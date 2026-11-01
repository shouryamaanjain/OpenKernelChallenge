# Build <dst> = <src> (a sub that already carries src/wqx_px2.cu via swap_wqxp2.py, e.g. sub_v119a) with its wqxp
# section re-generated from the current src/wqx_px2.cu (PLT = ABL 512 | 128: TMA bulk-store publish of the PL writers)
# and PLT twins (ABL | 128) of the pooler m=128 PL candidates.
#   python3 scratch/runs31/mk_sub_v119plt.py scratch/runs31/sub_v119a.py scratch/runs31/sub_v119plt.py muse_proj_v119plt
import ast, re, sys
sys.path.insert(0, "/home/ubuntu/okc-work/muse_bf16_proj/scratch/a2a")
from swap_wqxp2 import renamed_src
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(SRC).read()
n0 = len(s)
k = s.index("\nCANDS = {")
e = s.index("\n}\n", k)
cd = ast.literal_eval(s[k + len("\nCANDS = "):e + 2])
pl = [c for c in cd[("pooler", 128)] if c[0] == "wqxp" and c[4] & 512]
assert pl, cd[("pooler", 128)]
if "--noplt" not in sys.argv:
    cd[("pooler", 128)] = list(cd[("pooler", 128)]) + [c[:4] + (c[4] | 128,) + c[5:] for c in pl]
configs = [c for v in cd.values() for c in v if c[0] == "wqxp"]
i = s.index("\n// ---- wqxp (scratch/a2a/swap_wqxp2.py, src/wqx_px2.cu) ----\n")
j = s.index("\n// ---- occ (", i)
s = s[:i] + renamed_src(configs) + s[j:]
k = s.index("\nCANDS = {")
e = s.index("\n}\n", k)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k + 1] + "\n".join(lines) + s[e + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, "w").write(s)
print(SRC, "->", DST, n0, len(s), "pooler m=128:", cd[("pooler", 128)])
