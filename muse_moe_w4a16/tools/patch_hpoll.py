"""A-path helper-warp knobs: HPOLL64 (the helper's poll loop sleeps 64 ns instead of 200: the W13 counts it polls set
ready1, which gates the loader's W2-row L1 touches) and HRT (HTOUCH's touch of each CTA's first phase-1 rows with plain
register loads instead of cp.async.ca, which completes in order behind the SM's in-flight bulk copies; the helper has
no per-slot barrier duty, unlike the loader where register touches lost). Default off = unchanged.
usage: python tools/patch_hpoll.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
END = src.index('_D1K_CUDA = r"""')


def rep(a, b, n=1):
    global src
    head, tail = src[:END], src[END:]
    assert head.count(a) == n, (a[:80], head.count(a))
    src = head.replace(a, b) + tail


rep("""#ifdef MOE_FR
    __nanosleep(64);
#else
    __nanosleep(200);
#endif""", """#if defined(MOE_FR) || defined(HPOLL64)
    __nanosleep(64);
#else
    __nanosleep(200);
#endif""")
rep("""  auto touch = [&](int e) {
    const int nc = min(S.cnt[e], 3), base = S.off[e];  // (L1 holds about 3 rows next to the weight ring)
    for (int t = 0; t < nc; t++) {""", """  auto touch = [&](int e) {
    const int nc = min(S.cnt[e], 3), base = S.off[e];  // (L1 holds about 3 rows next to the weight ring)
#ifdef HRT
    {
      const char* rw[3];
#pragma unroll
      for (int t = 0; t < 3; t++)
        rw[t] = reinterpret_cast<const char*>(p.inter + S.coff + (size_t)(t < nc ? (int)S.pairs[base + t] : 0) * HD);
      uint32_t tv[24];
#pragma unroll
      for (int k = 0; k < 24; k++) {
        tv[k] = 0u;
        if ((k >> 3) < nc)
          asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(tv[k]) : "l"(rw[k >> 3] + (lane + 32 * (k & 7)) * 32) : "memory");
      }
      uint32_t tacc = 0u;
#pragma unroll
      for (int k = 0; k < 24; k++) tacc ^= tv[k];
      if (tacc == 0x9e3779b9u) S.tscr[1].x = tacc;  // (never: keeps the touch loads)
      return;
    }
#endif
    for (int t = 0; t < nc; t++) {""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
