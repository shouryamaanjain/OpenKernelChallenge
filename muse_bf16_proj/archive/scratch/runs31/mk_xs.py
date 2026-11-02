# XS (rd code bit 61 -> MX template bit 3): the CTA's x slice [m][KBc k-blocks x 64] lives in shared memory (row stride
# KBc * 128 + 16 B: the fragment reads of one quarter-warp hit 8 distinct 16-B bank groups), filled once by cp.async
# from all threads right after the prologue's weight loads and completed through one mbarrier
# (cp.async.mbarrier.arrive.noinc); every x fragment is then an LDS instead of an L1 / L2 load (XJ 2 only: fragments
# just in time at the step start, so no ST-deep x registers). Only where the slice fits: o (K = 1024) at m <= 32,
# small slices. Host: the RDX launch adds 16 + m * (KBc * 128 + 16) bytes of dynamic shared memory.
#   python3 scratch/runs31/mk_xs.py <src.py> <dst.py> <module> "layer:m:(cand)" [...]   (cand: full XS code)
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:100])
    s = s.replace(old, new)
sub1('__host__ __device__ constexpr int code_mx(long long c) { return (int)((c >> 58) & 1); }',
     '__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 61) & 1) << 3)); }   // MX & 1: MX, MX & 8: XS')
sub1('''  if constexpr (MX) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''', '''  if constexpr (MX & 1) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''')
sub1('''  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  // MX: CTAs 132..143''', '''  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  // XS (MX & 8): x slice in shared memory (see the prologue); XJ 2 fragments by LDS
  constexpr bool XS = (MX & 8) != 0;
  static_assert(!XS || (XJ == 2 && RT == 1 && !(OPT & 2048) && !(OPT & 65536) && !(OPT & 128) && !(OPT & 2097152) && !(OPT & 4194304) && !(MX & 1)),
                "XS: XJ 2, RT 1, no F11 / EH / BQ / MINI / MW / MX");
  // MX: CTAs 132..143''')
# slice geometry + per-tile row addresses, right before loadx
sub1('''  uint4 xv[XJ ? 1 : ST][MT][2];
  auto loadx = [&](int slot, int n) {
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if constexpr (AB_NOX) {''', '''  uint4 xv[XJ ? 1 : ST][MT][2];
  // XS: [16 B mbarrier][m rows of KBc * 128 + 16 B] behind every other shared region of this candidate
  const uint32_t xs_rsb = (uint32_t)(((KB + S - 1) / S) * 128 + 16);
  const uint32_t xs_bar = (uint32_t)__cvta_generic_to_shared(red) + (uint32_t)smem_bytes(MT, WK, S, RT, CP, WR, OPT);
  uint32_t xsr[XS ? MT : 1];
#pragma unroll
  for (int i = 0; i < (XS ? MT : 1); i++) xsr[i] = xs_bar + 16u + (uint32_t)min(8 * i + g, m - 1) * xs_rsb + (uint32_t)(u0 * 64 + cc * 16) * 2u;
  uint32_t xco = 0;   // XS with LEAN: the current step's byte offset in the slice
  auto lds128x = [&](uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v; };
  auto loadx = [&](int slot, int n) {
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if constexpr (XS) {
        xv[slot][i][0] = lds128x(xsr[i] + (uint32_t)n * 128u); xv[slot][i][1] = lds128x(xsr[i] + (uint32_t)n * 128u + 16u);
      } else if constexpr (AB_NOX) {''')
# LEAN XJ 2 path
sub1('''    if constexpr (LEAN && XJ == 2) {
#pragma unroll
      for (int i = 0; i < MT; i++) { const __nv_bfloat16* q = xcr + trow[i]; xv[0][i][0] = ldx(q); xv[0][i][1] = ldx(q + 8); }
      xcr += 64;
    }''', '''    if constexpr (LEAN && XJ == 2 && XS) {
#pragma unroll
      for (int i = 0; i < MT; i++) { xv[0][i][0] = lds128x(xsr[i] + xco); xv[0][i][1] = lds128x(xsr[i] + xco + 16u); }
      xco += 128u;
    } else if constexpr (LEAN && XJ == 2) {
#pragma unroll
      for (int i = 0; i < MT; i++) { const __nv_bfloat16* q = xcr + trow[i]; xv[0][i][0] = ldx(q); xv[0][i][1] = ldx(q + 8); }
      xcr += 64;
    }''')
# fill after the prologue's weight loads
sub1('''  if constexpr (CP == 0 && XJ) { LAYER_WAIT(); LAYER_TRIGGER(); }
  if constexpr (!NOOP) order_point(m);''', '''  if constexpr (CP == 0 && XJ) { LAYER_WAIT(); LAYER_TRIGGER(); }
  if constexpr (XS) {
    // XS fill: every thread copies its 16-B chunks of the slice (rows t < m, this rank's k-blocks), then arrives on the
    // mbarrier once they have landed (noinc: counted by the init); the steps wait on it before their first fragment
    if (threadIdx.x == 0) { mbar_init(xs_bar, (int)blockDim.x); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
    __syncthreads();
    const int nch_ = m * KBc * 8;
    for (int c_ = threadIdx.x; c_ < nch_; c_ += blockDim.x) {
      const int t_ = c_ / (KBc * 8), q_ = c_ - t_ * (KBc * 8);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(xs_bar + 16u + (uint32_t)t_ * xs_rsb + (uint32_t)q_ * 16u),
                   "l"(x + (size_t)t_ * K + (size_t)kb0 * 64 + q_ * 8) : "memory");
    }
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(xs_bar) : "memory");
  }
  if constexpr (!NOOP) order_point(m);''')
# wait right before the main loop
sub1('''  if constexpr (KUC > 0) {
    static_assert(KUC % ST == 0, "KUC: whole ST groups");''', '''  if constexpr (XS) asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(xs_bar) : "memory");
  if constexpr (KUC > 0) {
    static_assert(KUC % ST == 0, "KUC: whole ST groups");''')
# host: shared memory of the slice
sub1('''    const int smem = rd::smem_bytes(mt, wk, cs, 1, cp_, wr_, opt_) + ((opt_ & (2048 | 16384)) ? wk * wr_ * (2048 + rs) : 0)''',
     '''    const int smem = rd::smem_bytes(mt, wk, cs, 1, cp_, wr_, opt_) + ((rd::code_mx(code) & 8) ? 16 + m * ((int)((KB + cs - 1) / cs) * 128 + 16) : 0) + ((opt_ & (2048 | 16384)) ? wk * wr_ * (2048 + rs) : 0)''')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
KBL = {'pooler': 128, 'qkv_gate': 128, 'o': 16, 'unpooler': 64}
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {tuple(int(v) for v in e) for e in ents}
newx, added = [], []
for spec in sys.argv[4:]:
    layer, m, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    assert c[0] == 'rd' and (c[5] >> 61) & 1 and (c[5] >> 1) & 1 and (c[5] >> 10) & 1 and (c[5] >> 5) & 1, ('XS needs XJ 2 + KUC', c)
    key = (layer, int(m))
    if c not in cd[key]: cd[key] = list(cd[key]) + [c]; added.append((key, c))
    e = (c[1], c[2], c[3], c[4], KBL[layer] // (c[4] * c[3]), c[5])
    if e not in have and e not in newx: newx.append(e)
s = s.replace(xl.group(0), xl.group(0) + ''.join(f' RDX({", ".join(str(v) for v in e)})' for e in newx), 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; XS cands', len(added), '; RDX +', len(newx))
for k, t in added: print('  ', k, t)
