# Build <dst> = <src> + VEF (rd code bit 45 -> OPT bit 25, with VEE): the VE correction pass runs BEFORE the main loop
# (right after the prologue loads; VEP's x gather is issued before it) instead of after unit 0's step, so its records /
# x gathers / mma overlap the wait for the first weight units (o m=1/8: both units of a warp land at the end of the
# initial burst, so VE / VEP / VEE all keep the pass on the critical path: H200 judge ratios tie at 1.385-1.390, the
# escape-free twin is ~0.48 us faster). Same exact products, added first (FP32 order only).
# Candidates: VEF twins (code + 2^45) of every VEE candidate (code bit 38) at m = 1 / 8 (o, qkv, pooler, unpooler).
#   python3 scratch/runs31/mk_sub_v119vf.py scratch/runs31/sub_v119a.py scratch/runs31/sub_v119vf.py muse_proj_v119vf
import re, sys
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
n0 = len(src)
VF = 1 << 45

def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)

# 1. code bit 45 -> OPT bit 25
sub1('__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 43) & 1) << 29) |',
     '__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 45) & 1) << 25) | (int)(((c >> 43) & 1) << 29) |')
# 2. option
sub1('''  constexpr bool VEE = VE && !SWE && (OPT & 16777216);''',
     '''  constexpr bool VEE = VE && !SWE && (OPT & 16777216);
  // code bit 45 (OPT 33554432, VEF, with VEE): the VE pass runs before the main loop (overlapping the first DRAM wait)
  constexpr bool VEF = VEE && (OPT & 33554432);''')
# 3. call sites: VEE after step 0 unless VEF; VEF before the loops
sub1('''      for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }''',
     '''      for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE && !VEF) { if (n0 + s == 0) ve_pass(); } }''')
sub1('''        step(s, n0 + s);
        if constexpr (VEE) { if (n0 + s == 0) ve_pass(); }''',
     '''        step(s, n0 + s);
        if constexpr (VEE && !VEF) { if (n0 + s == 0) ve_pass(); }''')
sub1('''  if constexpr (KUC > 0) {
    static_assert(KUC % ST == 0, "KUC: whole ST groups");''',
     '''  if constexpr (VEF) { if (!mw) ve_pass(); }
  if constexpr (KUC > 0) {
    static_assert(KUC % ST == 0, "KUC: whole ST groups");''')

# 4. candidates + instantiations: a VEF twin of every VEE rd candidate at m = 1 / 8
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(e[:4], int(e[5])): e for e in ents}
newe, n_add = [], 0
for key in ["'o', 1", "'o', 8", "'qkv_gate', 1", "'qkv_gate', 8", "'pooler', 1", "'pooler', 8", "'unpooler', 1", "'unpooler', 8"]:
    m_ = re.search(r"^    \(" + re.escape(key) + r"\): \[(.*)\],$", src, re.M)
    assert m_, key
    cands = eval('[' + m_.group(1) + ']')
    add = []
    for c in cands:
        if c[0] == 'rd' and len(c) > 5 and (c[5] >> 38) & 1 and (c[5] >> 23) & 1 and not (c[5] >> 37) & 1 and not (c[5] >> 43) & 1:
            tw = c[:5] + (c[5] | VF,)
            if tw not in cands and tw not in add:
                add.append(tw)
                b = have.get((tuple(str(v) for v in c[1:5]), c[5]))
                assert b, ('no RDX for', c)
                k2 = (tuple(str(v) for v in c[1:5]), c[5] | VF)
                if k2 not in have:
                    have[k2] = b
                    newe.append(f'RDX({b[0]}, {b[1]}, {b[2]}, {b[3]}, {b[4]}, {c[5] | VF})')
    n_add += len(add)
    src = src.replace(m_.group(0), '    (' + key + '): [' + ', '.join(repr(c) for c in cands + add) + '],', 1)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)

mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, n0, len(src), 'twins', n_add, 'RDX', len(newe), mods[0], '->', MOD)
