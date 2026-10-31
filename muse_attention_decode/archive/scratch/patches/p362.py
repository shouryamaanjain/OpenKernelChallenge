# p362: attn8g3 FULL: the gatherer requests its chunk's first GIX tiles of page-table entries before the barrier inits
# (full attention needs no length for them); thread 384 inits the barriers afterwards.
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
rep('''  // ---- 1. barriers (the gatherer's first thread, before any load: CTA-local barriers need no cluster fence), loads
  if (tid == 384) {''', '''  if constexpr (FULL) {   // the chunk's first GIX tiles of page-table entries first: positions q * chunk + ..., no length needed
    if (is_gather) {
      if (wtid < TILE) {
        const int* ptab0 = p.page_table + (size_t)b * p.max_pages;
        const int p00 = q * chunk, nt0 = (chunk + TILE - 1) / TILE, maxpos0 = p.max_pages << psh;
        #pragma unroll 1
        for (int tl = 0; tl < GIX; tl++) {
          if (tl < nt0) {
            const int pos = p00 + tl * TILE + wtid;
            const bool ok = pos < maxpos0;
            cp_async4(smem_u32(idxr + (tl % (2 * GS3)) * TILE + 2 * (wtid & 31) + (wtid >> 5)), ptab0 + (ok ? (pos >> psh) : 0), ok ? 4 : 0);
          }
          if (tl == G3PD - 1) cp_commit();
        }
      } else {
        cp_commit();
      }
      cp_commit();
    }
  }
  // ---- 1. barriers (a gatherer thread, before any load: CTA-local barriers need no cluster fence), loads. Full attention:
  // warp 14 (no entry copies in flight: a warp's mbarrier.init waits for its outstanding cp.async)
  if (tid == (FULL ? 448 : 384)) {''')
rep('''    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup
    for (int tl = 0; tl < G3PD; tl++) issue_idx(tl);
    cp_commit();
    for (int tl = G3PD; tl < GIX; tl++) issue_idx(tl);
    cp_commit();''', '''    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup
    if constexpr (!FULL) {   // (full attention requested them before the inits)
      for (int tl = 0; tl < G3PD; tl++) issue_idx(tl);
      cp_commit();
      for (int tl = G3PD; tl < GIX; tl++) issue_idx(tl);
      cp_commit();
    }''')
src = src[:a] + k + src[b:]
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
