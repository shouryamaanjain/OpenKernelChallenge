# GS (rd code bit 60 -> MX template bit 2): a K split over S CTAs per strip WITHOUT a cluster launch. The S CTAs of a
# strip are plain CTAs (blockIdx = strip S + rank, same unit / record layout as the cluster split); each one reduces its
# WK warps as for S = 1 and then adds its partial outputs into a counted fixed-point scratch word per (row, token)
# (atom.relaxed.gpu.add.u64: count in bits 56-63 + biased 2^-40 fixed point, bias 2^51 per contribution, as BQ); the
# contributor that gets count S - 1 back holds the full sum: converts, stores BF16 and re-zeroes the word. Integer adds:
# exact and order-independent. Scratch = [N][16] u64 behind the candidate's record table (zeroed in prepare).
# Motivation: the H200 toy probe_tq3 ran qkv m=1 at 288 x 16 warps (K halves, 3 CTAs/SM) at the bare stream (7.30 vs
# 8.6 for rd's 144 x 16), but only WITHOUT a cluster launch; the real LEAN (1,1,16,2) test used cluster pairs.
#   python3 scratch/runs31/mk_gs.py <src.py> <dst.py> <module> "layer:m:(cand)" [...]   (cand: ('rd', MT, ST, WK, S, code))
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)
sub1('__host__ __device__ constexpr int code_mx(long long c) { return (int)((c >> 58) & 1); }',
     '__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 60) & 1) << 2)); }   // MX & 1: MX, MX & 4: GS')
sub1('''  if constexpr (MX) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''', '''  if constexpr (MX & 1) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''')
# GS flag + guards
sub1('''  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  // MX: CTAs 132..143''', '''  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  // GS (MX & 4): K split over S plain CTAs (no cluster), u64 fixed-point combine in global memory (see the store loop)
  constexpr bool GS = (MX & 4) != 0;
  static_assert(!GS || (S > 1 && !OWNER && !BQ && !MINI && !MWX && !(MX & 1) && RT == 1 && WR == 1 && MT <= 2 && !ALN_GS_FORBID),
                "GS: S > 1 plain CTAs, RT = WR = 1, MT <= 2, no owner split / BQ / MINI / MW / MX / ALN");
  // MX: CTAs 132..143''')
s = s.replace('!ALN_GS_FORBID', '!((OPT >> 28) & 1)')   # ALN = OPT bit 28 (code bit 55)
sub1('''  if (S > 1) {
    if ((OWNER || rank == 0) && threadIdx.x == 0) {''', '''  if (S > 1 && !GS) {
    if ((OWNER || rank == 0) && threadIdx.x == 0) {''')
sub1('''  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  RDT(3)''', '''  if (S > 1 && !GS) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  RDT(3)''')
sub1('''    if (S > 1 && rank > 0) {
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * NI + idx);''', '''    if (S > 1 && !GS && rank > 0) {
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * NI + idx);''')
sub1('''    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }''', '''    if (S > 1 && !GS) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }''')
sub1('''    const int rA = (MINI || MWX) ? (int)rmA : row, rB = (MINI || MWX) ? (int)rmB : row + 8;   // MINI / MW: rows through the host table
    if constexpr (ALN) { v.x *= osc; v.y *= osc; v.z *= osc; v.w *= osc; }   // 2^-k: exact''', '''    const int rA = (MINI || MWX) ? (int)rmA : row, rB = (MINI || MWX) ? (int)rmB : row + 8;   // MINI / MW: rows through the host table
    if constexpr (GS) {
      // GS: [N][16] u64 words behind the record table; all of this thread's atomics first (one round trip), then the
      // contributor that got count S - 1 back converts, stores and re-zeroes
      unsigned long long* scr = (unsigned long long*)(esc + (size_t)gridDim.x * NW * RD_ESR);
      const float vv[4] = {v.x, v.y, v.z, v.w};
      unsigned long long ad[4], ol[4];
#pragma unroll
      for (int c4 = 0; c4 < 4; c4++) {
        const int rw = (c4 >> 1) ? rB : rA, tt = tok + (c4 & 1);
        ad[c4] = (1ull << 56) + (unsigned long long)(__double2ll_rn((double)vv[c4] * 1099511627776.0) + (1ll << 51));   // 2^40
        ol[c4] = 0ull;
        if (tt < m) asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;" : "=l"(ol[c4]) : "l"(scr + (size_t)rw * 16 + tt), "l"(ad[c4]) : "memory");
      }
#pragma unroll
      for (int c4 = 0; c4 < 4; c4++) {
        const int rw = (c4 >> 1) ? rB : rA, tt = tok + (c4 & 1);
        if (tt < m && (ol[c4] >> 56) == (unsigned long long)(S - 1)) {
          const long long tot = (long long)((ol[c4] & ((1ull << 56) - 1)) + (ad[c4] & ((1ull << 56) - 1))) - (long long)S * (1ll << 51);
          out[(size_t)tt * N + rw] = __float2bfloat16_rn((float)((double)tot * 9.094947017729282e-13));   // 2^-40
          asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(scr + (size_t)rw * 16 + tt), "l"(0ull) : "memory");
        }
      }
      continue;
    }
    if constexpr (ALN) { v.x *= osc; v.y *= osc; v.z *= osc; v.w *= osc; }   // 2^-k: exact''')
# host launch: GS = plain launch of strips / WR x S CTAs
sub1('''    if (cs == 1) { kf<<<strips_ / wr_, wk * wr_ * 32''', '''    if (cs == 1 || (rd::code_mx(code) & 4)) { kf<<<strips_ / wr_ * ((rd::code_mx(code) & 4) ? cs : 1), wk * wr_ * 32''')
# host plan: the GS scratch behind the record table
sub1('''                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 58) & 1:   # MX: the packed strips ride behind the record table''',
     '''                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 60) & 1:   # GS: u64 combine scratch [rows][16] behind the record table
                          pl_ = st["plans"][key]
                          assert pl_.dtype == torch.int32 and pl_.numel() == Sl * CS_ * WK_ * RD_ESR_HOST, ("GS: record table", pl_.dtype, pl_.numel())
                          st["plans"][key] = torch.cat([pl_.flatten(), torch.zeros(Sl * 16 * 16 * 2, dtype=torch.int32, device=pl_.device)]).contiguous()
                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 58) & 1:   # MX: the packed strips ride behind the record table''')
# candidates
k0 = s.index("\\nCANDS = {".replace('\\\\', '\\')) if False else s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
KB = {'pooler': 128, 'qkv_gate': 128, 'o': 16, 'unpooler': 64}
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {tuple(int(v) for v in e) for e in ents}
newx, added = [], []
for spec in sys.argv[4:]:
    layer, m, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    assert c[0] == 'rd' and (c[5] >> 60) & 1 and c[4] > 1 and (c[5] >> 5) & 1, c
    key = (layer, int(m))
    if c not in cd[key]: cd[key] = list(cd[key]) + [c]; added.append((key, c))
    e = (c[1], c[2], c[3], c[4], KB[layer] // (c[4] * c[3]), c[5])
    if e not in have and e not in newx: newx.append(e)
s = s.replace(xl.group(0), xl.group(0) + ''.join(f' RDX({", ".join(str(v) for v in e)})' for e in newx), 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; GS cands', len(added), '; RDX +', len(newx))
for k, t in added: print('  ', k, t)
