# p367: attn8g3 V1F (verify1 full): the CTA's whole page-table chunk (<= 2 GS3 tiles) by ONE TMA bulk copy issued first thing
# by the gatherer's first thread (before its barrier inits), instead of 4-byte cp.async entries in two groups (1536 per CTA:
# the LSU processes those per thread, ~1/clk, so the prologue gathers queued behind them: issued at ~1.96 us locally).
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
# 1. entry barrier + bulk copy first thing (thread 384), tail entries by plain loads
rep('''  __shared__ __align__(8) uint64_t idx_bar[2 * GS3];
  const uint32_t idxb0 = smem_u32(idx_bar);
''', '''  __shared__ __align__(8) uint64_t idx_bar[2 * GS3];
  const uint32_t idxb0 = smem_u32(idx_bar);
  __shared__ __align__(8) uint64_t ent_bar;   // V1F: the chunk's page-table entries landed (bulk copy)
''')
rep('''  // ---- 1. barriers (the gatherer's first thread, before any load: CTA-local barriers need no cluster fence), loads
  if (tid == 384) {''', '''  // V1F: the chunk's entries (positions q * chunk.., no length needed) in natural order at idxr[esh + k], one bulk copy for the
  // 16-byte aligned span, plain loads for the (<= 3) entries after it
  int esh = 0, ekb = 0, env = 0;
  if constexpr (V1F) {
    const int* ptab0 = p.page_table + (size_t)b * p.max_pages;
    const int p00 = q * chunk;
    env = max(0, min((chunk + TILE - 1) / TILE * TILE, p.max_pages - p00));
    const uintptr_t ea = reinterpret_cast<uintptr_t>(ptab0 + p00), ea0 = ea & ~(uintptr_t)15;
    const uintptr_t ea1 = reinterpret_cast<uintptr_t>(ptab0 + p00 + env) & ~(uintptr_t)15;
    esh = (int)((ea - ea0) >> 2);
    ekb = ea1 > ea ? (int)((ea1 - ea) >> 2) : 0;
    if (tid == 384) {
      mbar_init(smem_u32(&ent_bar), 1);
      if (ekb > 0) {
        mbar_arrive_expect_tx(smem_u32(&ent_bar), (uint32_t)(ea1 - ea0));
        bulk_g2s(smem_u32(idxr), reinterpret_cast<const void*>(ea0), (uint32_t)(ea1 - ea0), smem_u32(&ent_bar));
      } else {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(smem_u32(&ent_bar)) : "memory");
      }
    }
  }
  // ---- 1. barriers (the gatherer's first thread, before any load: CTA-local barriers need no cluster fence), loads
  if (tid == 384) {''')
# 2. entry read in issue_gather
rep('''      const int2 r2 = *reinterpret_cast<const int2*>(idxr + (tl % (2 * GS3)) * TILE + 2 * ftk);
      const uint32_t r[2] = {(uint32_t)r2.x, (uint32_t)r2.y};''', '''      uint32_t r[2];
      if constexpr (V1F) {
        r[0] = (uint32_t)idxr[esh + ptl * TILE + ftk];
        r[1] = (uint32_t)idxr[esh + ptl * TILE + ftk + 32];
      } else {
        const int2 r2 = *reinterpret_cast<const int2*>(idxr + (tl % (2 * GS3)) * TILE + 2 * ftk);
        r[0] = (uint32_t)r2.x; r[1] = (uint32_t)r2.y;
      }''')
# 3. gatherer prologue
rep('''  if (is_gather) {
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup
    for (int tl = 0; tl < G3PD; tl++) issue_idx(tl);''', '''  if (V1F && is_gather) {
    if (wtid < env - ekb) idxr[esh + ekb + wtid] = __ldg(p.page_table + (size_t)b * p.max_pages + q * chunk + ekb + wtid);
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits, tail entries
    clip();
    mbar_wait(smem_u32(&ent_bar), 0);                    // the chunk's entries
    for (int tl = 0; tl < G3PD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GS3));
    }
  } else if (is_gather) {
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup
    for (int tl = 0; tl < G3PD; tl++) issue_idx(tl);''')
# 4. main loop: no entry waits / requests
rep('''      mbar_wait_cta(idxb0 + 8 * (tl % (2 * GS3)), (tl / (2 * GS3)) & 1);                      // its page-table entries''',
    '''      if constexpr (!V1F) mbar_wait_cta(idxb0 + 8 * (tl % (2 * GS3)), (tl / (2 * GS3)) & 1);  // its page-table entries''')
rep('''      if (tl + GIX - G3PD < ntiles) {
        issue_idx(tl + GIX - G3PD);''', '''      if (!V1F && tl + GIX - G3PD < ntiles) {
        issue_idx(tl + GIX - G3PD);''')
src = src[:a] + k + src[b:]
# host: V1F only when the chunk fits the entry ring
old = '    if (window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0) k3 = attn8g3_kernel<true, false, true>;   // verify1 full'
assert src.count(old) == 1
src = src.replace(old, '    if (window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0 && (chunk + TILE - 1) / TILE <= 2 * G3S_FULL) k3 = attn8g3_kernel<true, false, true>;   // verify1 full')
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
