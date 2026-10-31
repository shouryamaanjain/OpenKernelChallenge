# p372 (on v369): attn8g3 prologue. (1) The gatherer warps load the length / scales BEFORE thread 384's barrier inits (warp 12
# waited ~0.35 us of inits before even requesting the length; sliding entries and the full-attention clip need it).
# (2) Sliding windows with pages of 1: the CTA's page-table entries ([p0, p0 + 64 ntiles), <= 2 GS3 tiles) by one TMA bulk
# copy as soon as the length is known (as v367 for verify1 full) instead of two groups of 4-byte cp.async (the prologue
# gathers queued behind the second group: issued ~0.7 us after the first entries landed).
import sys, re
src_path, dst_path, mod = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(src_path).read()
a = src.index('template <bool FULL, bool V1S = false, bool V1F = false>   // full attention / sliding windows compiled apart')
b = src.index('// ================================================================ lean verify1 sliding')
k = src[a:b]
def rep(old, new, cnt=1):
    global k
    n = k.count(old)
    assert n == cnt, (old, n)
    k = k.replace(old, new)
# (1) length / scales: gatherer first, consumers after their row copies
rep('''  // ---- 1. barriers (the gatherer's first thread, before any load: CTA-local barriers need no cluster fence), loads
  if (tid == 384) {''', '''  int s = 0;
  float ks = 0.f, vs = 0.f;
  if (is_gather) { s = __ldg(p.seq_lens + b); ks = __ldg(p.k_scale); vs = __ldg(p.v_scale); }   // before the inits below
  // ---- 1. barriers (the gatherer's first thread, before any load: CTA-local barriers need no cluster fence), loads
  if (tid == 384) {''')
rep('''  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (Kp > 1 && tid == 32 && q == 0) {   // the head's accumulators and counters into L2''', '''  if (!is_gather) { s = __ldg(p.seq_lens + b); ks = __ldg(p.k_scale); vs = __ldg(p.v_scale); }
  if (Kp > 1 && tid == 32 && q == 0) {   // the head's accumulators and counters into L2''')
# (2) sliding bulk entries: the entry barrier is initialized by thread 384 with the others; the copy once p0 is known
rep('''    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }''', '''    if constexpr (!FULL) mbar_init(smem_u32(&ent_bar), 1);
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }''')
rep('''  const bool reord = window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;''', '''  const bool reord = window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  // sliding windows, pages of 1: the share's entries in natural order at idxr[esh + k] by one bulk copy (thread 384, once the
  // inits are done; tail entries by plain loads)
  const bool sbulk = !FULL && psh == 0 && ntiles <= 2 * GS3;
  if (!FULL && sbulk && is_gather) {
    const int* ptab0 = p.page_table + (size_t)b * p.max_pages;
    env = max(0, min(ntiles * TILE, p.max_pages - p0));
    const uintptr_t ea = reinterpret_cast<uintptr_t>(ptab0 + p0), ea0 = ea & ~(uintptr_t)15;
    const uintptr_t ea1 = reinterpret_cast<uintptr_t>(ptab0 + p0 + env) & ~(uintptr_t)15;
    esh = (int)((ea - ea0) >> 2);
    ekb = ea1 > ea ? (int)((ea1 - ea) >> 2) : 0;
    if (tid == 384) {
      if (ekb > 0) {
        mbar_arrive_expect_tx(smem_u32(&ent_bar), (uint32_t)(ea1 - ea0));
        bulk_g2s(smem_u32(idxr), reinterpret_cast<const void*>(ea0), (uint32_t)(ea1 - ea0), smem_u32(&ent_bar));
      } else {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(smem_u32(&ent_bar)) : "memory");
      }
    }
  }''')
rep('''      uint32_t r[2];
      if constexpr (V1F) {''', '''      uint32_t r[2];
      if (V1F || sbulk) {''')
rep('''  if (V1F && is_gather) {
    if (wtid < env - ekb) idxr[esh + ekb + wtid] = __ldg(p.page_table + (size_t)b * p.max_pages + q * chunk + ekb + wtid);''',
    '''  if ((V1F || sbulk) && is_gather) {
    if (wtid < env - ekb) idxr[esh + ekb + wtid] = __ldg(p.page_table + (size_t)b * p.max_pages + (V1F ? q * chunk : p0) + ekb + wtid);''')
rep('''    if constexpr (FULL) clip();
    mbar_wait(smem_u32(&ent_bar), 0);                    // the chunk's entries''', '''    if constexpr (FULL) clip();
    mbar_wait(smem_u32(&ent_bar), 0);                    // the chunk's entries''') if 'if constexpr (FULL) clip();\n    mbar_wait' in k else None
rep('''      if constexpr (!V1F) mbar_wait_cta(idxb0 + 8 * (tl % (2 * GS3)), (tl / (2 * GS3)) & 1);  // its page-table entries''',
    '''      if (!(V1F || sbulk)) mbar_wait_cta(idxb0 + 8 * (tl % (2 * GS3)), (tl / (2 * GS3)) & 1);  // its page-table entries''')
rep('''      if (!V1F && tl + GIX - G3PD < ntiles) {''', '''      if (!(V1F || sbulk) && tl + GIX - G3PD < ntiles) {''')
src = src[:a] + k + src[b:]
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
