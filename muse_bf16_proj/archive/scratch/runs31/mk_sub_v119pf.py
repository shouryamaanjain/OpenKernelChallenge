# Build scratch/runs31/sub_v119pf.py = sub_v118u + PFA (rd code bit 44 -> OPT bit 30): right after its prologue loads,
# every warp issues prefetch.global.L2 for every 128 B line of all its units, so the whole weight stream is requested at
# t = 0 (DRAM-bound from the start) and the warp's own unit chain runs on L2 latency instead of a chain of DRAM latencies
# (qkv m = 1 / 8: 16 warps per SM, ~24 KB in flight, loop ends 0.5 - 1 us after the stream on the H200).
# Candidates: PFA twins of the rd picks of qkv / o (m = 1 / 8 / 16) and unpooler (m = 1 / 8; 6.3 MB slice).
import re, sys
SRC = sys.argv[1] if len(sys.argv) > 1 else 'scratch/runs31/sub_v118u.py'
DST = sys.argv[2] if len(sys.argv) > 2 else 'scratch/runs31/sub_v119pf.py'
MOD = sys.argv[3] if len(sys.argv) > 3 else 'muse_proj_v119pf'
src = open(SRC).read()
n0 = len(src)

def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)

# 1. code bit 44 -> OPT bit 30
sub1('__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 43) & 1) << 29) |',
     '__host__ __device__ constexpr int code_opt(long long c) { return (int)(((c >> 44) & 1) << 30) | (int)(((c >> 43) & 1) << 29) |')

# 2. kernel: the option and the prefetch right after the unit addressing
sub1('''  constexpr bool MINI = OPT & 2097152;               // + two mini rows per CTA (code bit 35, see code_opt)''',
'''  constexpr bool MINI = OPT & 2097152;               // + two mini rows per CTA (code bit 35, see code_opt)
  constexpr bool PFA = OPT & 1073741824;             // code bit 44: every unit of the warp prefetched into L2 at t = 0''')
sub1('''  const uint8_t* wl0 = w + ((size_t)blockIdx.x * NW + warp) * ub0 + lane * 16;
  const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;''',
'''  const uint8_t* wl0 = w + ((size_t)blockIdx.x * NW + warp) * ub0 + lane * 16;
  const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;
  if constexpr (PFA) {   // the warp's units n = 0 .. nu - 1 sit at w + n sstride + (CTA warp) UB: 12 lines each
    static_assert(!PFA || (RT == 1 && WR == 1 && !ERI && !F11R && CP == 0 && !F11), "PFA: plain register path");
    const uint8_t* wb_ = w + ((size_t)blockIdx.x * NW + warp) * UB;
    for (int i = lane; i < nu * 12; i += 32) {
      const int n_ = i / 12;
      asm volatile("prefetch.global.L2 [%0];" :: "l"(wb_ + (size_t)n_ * sstride + (i - n_ * 12) * 128) : "memory");
    }
  }''')

# 3. candidates: PFA twins (code + 2^44) of the rd picks that satisfy the static_assert
PF = 1 << 44
def twins(line_key, keep):
    global src
    m_ = re.search(r"^    \(" + re.escape(line_key) + r"\): \[(.*)\],$", src, re.M)
    assert m_, line_key
    body = m_.group(1)
    cands = eval('[' + body + ']')
    add = []
    for c in cands:
        if c[0] != 'rd' or len(c) < 6 or not keep(c):
            continue
        code = c[5]
        wr = 1 << ((code >> 11) & 3); cp = (code >> 3) & 3
        if wr != 1 or cp != 0 or (code >> 33) & 1 or (code >> 35) & 1 or (code >> 21) & 1 or (code >> 29) & 1 or (code >> 22) & 1 and not (code >> 23) & 1:
            continue
        add.append(c[:5] + (code | PF,))
    new = '    (' + line_key + '): [' + ', '.join(repr(c) for c in cands + add) + '],'
    src = src.replace(m_.group(0), new, 1)
    return len(add)

TWINS = []
n_add = 0
for key in ["'qkv_gate', 1", "'qkv_gate', 8", "'qkv_gate', 16", "'o', 1", "'o', 8", "'o', 16", "'unpooler', 1", "'unpooler', 8"]:
    n_add += twins(key, lambda c: True)

# 4. template instantiations: an RDX entry per new code, copied from its base code's entry
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
assert xl
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(e[:4], int(e[5])): e for e in ents}
newe = []
for c in re.findall(r"\('rd', (\d+), (\d+), (\d+), (\d+), (\d+)\)", src):
    code = int(c[4])
    if not (code >> 44) & 1 or (tuple(c[:4]), code) in have:
        continue
    b = have.get((tuple(c[:4]), code - PF))
    assert b, (c, 'no base RDX')
    e = f'RDX({b[0]}, {b[1]}, {b[2]}, {b[3]}, {b[4]}, {code})'
    have[(tuple(c[:4]), code)] = b
    newe.append(e)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)
print('RDX entries added', len(newe))

mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, n0, len(src), 'twins', n_add, 'module', mods[0], '->', MOD)
