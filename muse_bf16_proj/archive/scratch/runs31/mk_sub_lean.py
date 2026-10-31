# Build scratch/runs31/sub_v114lean.py = sub_v113vee2 + rd LEAN (code bit 41 -> OPT 134217728): with VE escapes and no
# next-early, each k16 step's decode is followed at once by its mma (x fragments taken before the decode), so only 4 of
# the 16 decoded A registers are live; goal: (1,1,16,2) qkv at OB3 (3 x 512 threads / SM, <= 40 registers, no spill).
# + the unpooler m=8 VEE rd winner offered at unpooler m=1.
import ast
src = open('scratch/runs31/sub_v113vee2.py').read()
src = src.replace('load_inline("muse_proj_v113vee2"', 'load_inline("muse_proj_v114lean"', 1)
assert 'muse_proj_v114lean' in src
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:80])
    src = src.replace(old, new)
rep('__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 38) & 1) << 24) |',
    '__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 41) & 1) << 27) | (int)(((c >> 38) & 1) << 24) |')
rep('  constexpr bool VEE = VE && !SWE && (OPT & 16777216);\n',
    '  constexpr bool VEE = VE && !SWE && (OPT & 16777216);\n'
    '  // code bit 41 (OPT 134217728, LEAN; VE escapes, no NE): decode + mma per k16 step (x taken before the decode), so\n'
    '  // only 4 decoded A registers are live: 3 x 512-thread CTAs per SM fit in 40 registers\n'
    '  constexpr bool LEAN = (OPT & 134217728) && !F11 && !EH && !FX && !MINI && !MWX && CP == 0 && !NE && !(OPT & 256) && !(OPT & 128) && VE && RT == 1;\n')
# take x before the decode
rep('''    uint32_t a[RT][16];
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint4* u_ = NE ? cur[NE ? r : 0] : wv[s][r];''', '''    if constexpr (LEAN) take_x();
    uint32_t a[RT][16];
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint4* u_ = NE ? cur[NE ? r : 0] : wv[s][r];''')
rep('''        a[r][4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
      }
      if constexpr (EH) {''', '''        a[r][4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
        if constexpr (LEAN) {
#pragma unroll
          for (int i = 0; i < MT; i++) mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
        }
      }
      if constexpr (EH) {''')
rep('    if constexpr (!NE || XJ) take_x();\n    if constexpr (CP > 0) {\n      if (n + CP < nu) issue_w(n + CP);',
    '    if constexpr ((!NE || XJ) && !LEAN) take_x();\n    if constexpr (CP > 0) {\n      if (n + CP < nu) issue_w(n + CP);')
rep('''          if constexpr (AB_NOMMA) {   // keep the decode and x alive without the tensor core
            const uint32_t h = a[r][4 * st] ^ a[r][4 * st + 1] ^ a[r][4 * st + 2] ^ a[r][4 * st + 3] ^ b[i][2 * st] ^ b[i][2 * st + 1];''',
    '''          if constexpr (LEAN) {
          } else if constexpr (AB_NOMMA) {   // keep the decode and x alive without the tensor core
            const uint32_t h = a[r][4 * st] ^ a[r][4 * st + 1] ^ a[r][4 * st + 2] ^ a[r][4 * st + 3] ^ b[i][2 * st] ^ b[i][2 * st + 1];''')
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
LEAN, VE, VEE, OB3 = 1 << 41, 1 << 23, (1 << 38) | (1 << 23), 3 << 13
add, rdx = {('qkv_gate', 1): [], ('qkv_gate', 8): []}, set()
for m, bases in ((1, (37, 101)), (8, (165, 229))):
    for b in bases:
        for esc in (VE, VEE):
            c = LEAN + esc + b + OB3
            add[('qkv_gate', m)].append(('rd', 1, 1, 16, 2, c)); rdx.add(f'RDX(1, 1, 16, 2, 4, {c})')
    for esc in (VE, VEE):   # LEAN at today's structure (OB 2 from the occupancy bit) and at 8-warp pairs (OB 4)
        c = LEAN + esc + bases[1]
        add[('qkv_gate', m)].append(('rd', 1, 1, 16, 1, c)); rdx.add(f'RDX(1, 1, 16, 1, 8, {c})')
        add[('qkv_gate', m)].append(('rd', 1, 1, 8, 2, c)); rdx.add(f'RDX(1, 1, 8, 2, 8, {c})')
add[('unpooler', 1)] = [('rd', 1, 2, 8, 4, 274890489957), ('rd', 1, 2, 8, 4, 8388709)]
rep('#define RD_XLIST ', '#define RD_XLIST ' + ' '.join(sorted(rdx)) + ' ')
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
for key, v in add.items():
    have = [tuple(c) for c in cd[key]]
    cd[key] = list(cd[key]) + [tuple(c) for c in v if tuple(c) not in have]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
open('scratch/runs31/sub_v114lean.py', 'w').write(src)
print(len(src), len(rdx), 'new RDX', {k: len(v) for k, v in add.items()})
