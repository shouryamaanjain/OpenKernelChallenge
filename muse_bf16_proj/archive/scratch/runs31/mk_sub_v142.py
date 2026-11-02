# Build <dst> = <src: sub_v141u.py> with the spilling twins fixed: (1) the BQX extra warps of MT >= 2 kernels (qkv m=16) are
# single-buffered (the double buffer + the MT 2 main loop spilled 88-96 B at the 96-register cap of 20 warps); (2) the BQX4
# twins (21 warps -> 80 regs < the ~92 the MT 1 main loop needs: 16-24 B stack) leave CANDS and RD_XLIST.
#   python3 scratch/runs31/mk_sub_v142.py scratch/runs31/sub_v141u.py scratch/runs31/sub_v142.py muse_proj_v142
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
B26 = 1 << 26


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


sub1('''      uint4 cw_[2][3], cx_[2][MT][2];''',
     '''      constexpr int NB = MT >= 2 ? 1 : 2;            // MT 2: single-buffered (double-buffered it spilled at the 96-reg cap)
      uint4 cw_[NB][3], cx_[NB][MT][2];''')
sub1('''      if (bqx_j < bq_len) ldu(0, bqx_j);
#pragma unroll
      for (int t = 0; t < BQXU; t++) {
        const int u = bqx_j + t * BQXN;
        if (u + BQXN < bq_len) ldu((t + 1) & 1, u + BQXN);
        if (u < bq_len) {''', '''      if (NB == 2 && bqx_j < bq_len) ldu(0, bqx_j);
#pragma unroll
      for (int t = 0; t < BQXU; t++) {
        const int u = bqx_j + t * BQXN;
        if (NB == 2) { if (u + BQXN < bq_len) ldu((t + 1) % NB, u + BQXN); }
        else if (u < bq_len) ldu(0, u);
        if (u < bq_len) {''')
for old in ('cw_[t & 1]', 'cx_[t & 1]'):
    n = src.count(old)
    assert n > 0, old
    src = src.replace(old, old.replace('[t & 1]', '[t % NB]'))
# drop the BQX4 twins (code bit 26 with BQ) from CANDS and RD_XLIST
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
nd = 0
for key in list(cd):
    keep = [c for c in cd[key] if not (c[0] == 'rd' and len(c) > 5 and (c[5] >> 24) & 1 and c[5] & B26)]
    nd += len(cd[key]) - len(keep); cd[key] = keep
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
kept = [e for e in ents if not ((int(e[5]) >> 24) & 1 and int(e[5]) & B26)]
src = src.replace(xl.group(0), '#define RD_XLIST ' + ' '.join(f'RDX({", ".join(e)})' for e in kept), 1)
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes; BQX4 cands dropped', nd, 'RDX', len(ents), '->', len(kept))
