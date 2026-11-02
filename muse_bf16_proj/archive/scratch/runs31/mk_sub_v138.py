# Build <dst> = <src: sub_v137bqx.py> + BQX for qkv m=16: (2, 1, 16, 1) VE-based BQ codes (no SWE warp, so 16 main + 1
# combine + 3 extra = 20 warps = 5 per SMSP -> the 96-register cap; the SWE twins' 21 warps capped MT 2 at 80 regs and
# spilled). The main warps keep exactly 8 units (v133bq's BQ2 gave them a 9th and lost 1.0 us on the H200); the 144 strips
# run on 132 CTAs instead of (2, 1, 4, 4)'s 576 cluster CTAs at 4-5 per SM. The code-bit comment block is brought up to
# date (OPT 128 = BQ; the closed F11 / MINI / MW paragraphs shortened) to stay under 1 MB.
#   python3 scratch/runs31/mk_sub_v138.py scratch/runs31/sub_v137bqx.py scratch/runs31/sub_v138.py muse_proj_v138
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
BQB, U2L, LEAN = 1 << 24, (1 << 52) | (1 << 53), 1 << 53


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


# comment block: OPT 128 is BQ now; closed features in one line each
a = src.index('// code bits 24-27 (probes only): ablations OPT 128 no mma')
b = src.index('// code bit 31 (OPT 131072, RS, with VE)', a)
src = src[:a] + '''// code bit 24 (OPT 128, BQ, qkv: 144 strips): 132 CTAs; CTA c also covers piece c / 12 (of 11) of extra strip 132 + c % 12,
// streamed by BQX extra warps after the main / SWE / combine warps; the combine warp adds the piece's partial into a
// counted fixed-point scratch word (atom.add.u64: count in bits 56-63) and the 11th contributor stores (see the BQ blocks).
// code bits 25-27 (probes only): ablations OPT 256 no decode (raw words as A), 512 no x loads, 1024 no escape patching
// code bit 21 (OPT 2048, F11): 11-bit units with ~1.3% escapes fixed through shared memory (closed on the H200, RESEARCH.md)
''' + src[b:]
a = src.index('// code bit 35 (OPT 2097152, MINI, S = RT = WR = 1, KUC = 8, N = 18 x CTAs)')
b = src.index('// code bit 37 (OPT 8388608, SWE, with VE)', a)
src = src[:a] + '''// code bit 35 (OPT 2097152, MINI): 128 CTAs of 18 rows for qkv (2 escape-free mini rows per CTA by one extra mma per
// k16 step); +0.6..0.8 us on the H200 (closed, RESEARCH.md)
''' + src[b:]
a = src.index('// code bit 36 (OPT 4194304, MW, S = RT = WR = 1, KUC > 0, N = 18 x CTAs)')
b = src.index('__host__ __device__ constexpr int code_opt(long long c)', a)
src = src[:a] + '''// code bit 36 (OPT 4194304, MW): the MINI rows streamed by two extra mini warps instead (closed with MINI)
''' + src[b:]

# qkv m=16: VE-based BQX at (2, 1, 16, 1)
M16 = [(8389221 & ~4) | BQB | U2L, (8389349 & ~4) | BQB | U2L, (8389349 & ~4) | BQB | LEAN]
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
have = set(re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1)))
add = [f'RDX(2, 1, 16, 1, 8, {c})' for c in M16 if ('2', '1', '16', '1', '8', str(c)) not in have]
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(add), 1)
k0 = src.index("\nCANDS = {")
e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
for c in M16:
    ch = ('rd', 2, 1, 16, 1, c)
    if ch not in cd[('qkv_gate', 16)]:
        cd[('qkv_gate', 16)] = list(cd[('qkv_gate', 16)]) + [ch]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes; qkv m=16 BQX', M16, 'RDX +', len(add))
