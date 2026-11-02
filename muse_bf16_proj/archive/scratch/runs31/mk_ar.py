# AR (rd code bit 59, passed as MX & 2): barrier-free CTA reduction for plain rd configs (S = RT = 1, no SWE / BQ /
# MINI / MW / RS / F11 / EH / ED / MX). Every warp adds its accumulators into one FP32 tile [8 MT tokens][16 WR + 4] (zeroed in
# the prologue after the first loads are issued) with red.shared.add.f32; the warp that arrives last (shared counter)
# converts the tile and stores 4 consecutive rows of one token per lane (one 8-byte store). Replaces: STS of every
# warp's partials, __syncthreads, NI threads summing WK float4 partials each, 4 scalar BF16 stores per thread.
# FP32 sums in arrival order (not a fixed order). Adds AR twins (code | 1 << 59) of the given candidates.
#   python3 scratch/runs31/mk_ar.py <src.py> <dst.py> <module> "layer:m:(cand)" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)
sub1('__host__ __device__ constexpr int code_mx(long long c) { return (int)((c >> 58) & 1); }',
     '__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 59) & 1) << 1)); }   // MX & 1: MX, MX & 2: AR')
sub1('''  if constexpr (MX) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''', '''  if constexpr (MX & 1) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''')
sub1('''  const bool mw = (MWX && warp >= NW) || (SWE && warp == NW)''', '''  // AR (code bit 59 -> MX & 2): barrier-free CTA reduction, see the epilogue
  constexpr bool AR = (MX & 2) != 0;
  static_assert(!AR || (S == 1 && RT == 1 && MT <= 4 && !SWE && !BQ && !MINI && !MWX && !RS && !F11 && !EH && !ED && !(MX & 1)),
                "AR: plain S = RT = 1 configs");
  const bool mw = (MWX && warp >= NW) || (SWE && warp == NW)''')
sub1('''  if constexpr (!NOOP) order_point(m);
#ifdef RD_ER4
  if constexpr (LATE_ESC && !ERI_REC''', '''  if constexpr (!NOOP) order_point(m);
  if constexpr (AR) {   // AR: zero the CTA's FP32 output tile + arrival counter (after the first loads went out)
    for (int j = threadIdx.x; j < 8 * MT * (16 * WR + 4) + 1; j += NW * 32) red[j] = 0.f;
    __syncthreads();
  }
#ifdef RD_ER4
  if constexpr (LATE_ESC && !ERI_REC''')
sub1('''  RDT(2)
  if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
''', '''  RDT(2)
  if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
  if constexpr (AR) {
    // AR: fragment value c of lane (g, cc), n-tile i, strip-in-CTA wr = (row 16 wr + g + 8 (c >> 1), token 8 i + 2 cc +
    // (c & 1)) -> tile [token][ARS = 16 WR + 4 floats]: for a fixed c the 32 lanes hit 32 distinct banks (2 ARS = 8 mod 32)
    constexpr int ARS = 16 * WR + 4, ART = 8 * MT * ARS;
    const uint32_t ts = (uint32_t)__cvta_generic_to_shared(red);
    const int wr = warp % WR;
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int c = 0; c < 4; c++)
        asm volatile("red.shared.add.f32 [%0], %1;" :: "r"(ts + 4u * (uint32_t)((8 * i + 2 * cc + (c & 1)) * ARS + 16 * wr + g + ((c >> 1) << 3))),
                     "f"(acc[0][i][c]) : "memory");
    __syncwarp();
    int last = 0;
    if (lane == 0) { __threadfence_block(); last = atomicAdd((int*)(red + ART), 1) == NW - 1; }
    last = __shfl_sync(0xffffffffu, last, 0);
    if (!last) return;
    __threadfence_block();
    __syncwarp();
#pragma unroll
    for (int j = 0; j < MT * WR; j++) {
      const int i = j / WR, sr = j % WR;
      const int t = 8 * i + (lane >> 2), q = lane & 3;   // token t, rows 4 q .. 4 q + 3 of strip sr
      if (t < m) {
        float v0, v1, v2, v3;
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v0), "=f"(v1), "=f"(v2), "=f"(v3) : "r"(ts + 4u * (uint32_t)(t * ARS + 16 * sr + 4 * q)) : "memory");
        if constexpr (ALN) { v0 *= osc; v1 *= osc; v2 *= osc; v3 *= osc; }
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v0, v1), hi = __floats2bfloat162_rn(v2, v3);
        uint2 pk;
        pk.x = *reinterpret_cast<const uint32_t*>(&lo);
        pk.y = *reinterpret_cast<const uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(out + (size_t)t * N + (strip + sr) * 16 + 4 * q) = pk;
      }
    }
    return;
  }
''')
# AR twins of the given candidates
k0 = s.index("\nCANDS = {")
e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
KB = {'pooler': 128, 'qkv_gate': 128, 'o': 16, 'unpooler': 64}
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {tuple(int(v) for v in e) for e in ents}
newx, added = [], []
B = lambda c, b: (c >> b) & 1
for spec in sys.argv[4:]:
    layer, m, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    assert c[0] == 'rd' and c[4] == 1, c
    code = c[5]
    assert not (B(code, 37) or B(code, 24) or B(code, 35) or B(code, 36) or B(code, 31) or B(code, 21) or B(code, 58) or B(code, 28) or (B(code, 30) and not B(code, 21))), ('not AR-eligible', c)
    t = c[:5] + (code | (1 << 59),)
    key = (layer, int(m))
    if t not in cd[key]: cd[key] = list(cd[key]) + [t]; added.append((key, t))
    kuc = KB[layer] // (c[4] * c[3]) if B(code, 5) else 0
    e = (c[1], c[2], c[3], c[4], kuc, t[5])
    if e not in have and e not in newx: newx.append(e)
s = s.replace(xl.group(0), xl.group(0) + ''.join(f' RDX({", ".join(str(v) for v in e)})' for e in newx), 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; AR twins', len(added), '; RDX +', len(newx))
for k, t in added: print('  ', k, t)
