# Build tonight's scored variants: <base> + unpooler m=128 wqx CH1 ring candidates (5,5) / (5,6) (ABL 134352896 = the
# deployed pick 134615040 without CH2; H100 ctime 19.87-20.00 vs (4,3) CH2 20.35-20.54). The H200 tuner decides.
#   python3 scratch/runs31/mk_sub_v119.py scratch/runs31/sub_v118v.py scratch/runs31/sub_v119a.py muse_proj_v119a
#   python3 scratch/runs31/mk_sub_v119.py scratch/runs31/sub_v118u.py scratch/runs31/sub_v119b.py muse_proj_v119b
import re, sys
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
n0 = len(src)
P1 = 134615040 & ~262144
cfgs = [(5, 5), (5, 6)]
xl = re.search(r'^#define WQX_LIST\(X\) (.*)$', src, re.M)
assert xl and 'X(4, 3, 2, 134615040)' in xl.group(1)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(f'X({a}, {b}, 2, {P1})' for a, b in cfgs), 1)
old = "    ('unpooler', 128): [('wqx', 4, 3, 2, 134615040)],"
assert src.count(old) == 1
src = src.replace(old, "    ('unpooler', 128): [('wqx', 4, 3, 2, 134615040), " + ", ".join(f"('wqx', {a}, {b}, 2, {P1})" for a, b in cfgs) + "],")
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, n0, len(src), mods[0], '->', MOD)
