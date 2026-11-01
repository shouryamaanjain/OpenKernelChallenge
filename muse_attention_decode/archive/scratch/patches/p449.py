# p449: the up-front bucket sort (decode full, STAGES 3) without shared-memory aliasing stalls: ptxas kept every loop
# iteration's raw[] load behind the previous iteration's data-dependent store / atomic (LDS -> ATOMS|LDS -> STS -> next LDS,
# ~100 clk per entry, 84 entries per thread). Batches of SB entries: all loads, then the atomics / base loads, then the stores.
# usage: p449.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)

# (a) histogram with packed ranks, per landed piece
rep("""        const int lo = warp * 32 + lane;
        int k = ks + ((lo - ks) % NTHR + NTHR) % NTHR;
        #pragma unroll 4
        for (; k < ke; k += NTHR) {
          const int e = raw[k];
          const int r = atomicAdd(&wh[e >> bsh], 1);
          ovf |= r >= 1023;
          raw[k] = e | (min(r, 1023) << 22);
        }""",
"""        const int lo = warp * 32 + lane;
        int k = ks + ((lo - ks) % NTHR + NTHR) % NTHR;
        constexpr int SB = 8;
        #pragma unroll 1
        for (; k < ke; k += SB * NTHR) {
          int e[SB], r[SB];
          #pragma unroll
          for (int i = 0; i < SB; i++) e[i] = (k + i * NTHR < ke) ? raw[k + i * NTHR] : -1;
          #pragma unroll
          for (int i = 0; i < SB; i++) r[i] = e[i] >= 0 ? atomicAdd(&wh[e[i] >> bsh], 1) : 0;
          #pragma unroll
          for (int i = 0; i < SB; i++)
            if (e[i] >= 0) { ovf |= r[i] >= 1023; raw[k + i * NTHR] = e[i] | (min(r[i], 1023) << 22); }
        }""")
# (b) tail tiles copy
rep("""    const bool packed = rk && !any_ovf;
    for (int k = ns + tid; k < n; k += NTHR) sbuf[k] = raw[k];   // tail tiles keep their order (every piece has landed)""",
"""    const bool packed = rk && !any_ovf;
    #pragma unroll 1
    for (int k = ns + tid; k < n; k += 4 * NTHR) {   // tail tiles keep their order (every piece has landed)
      int v[4];
      #pragma unroll
      for (int i = 0; i < 4; i++) v[i] = (k + i * NTHR < n) ? raw[k + i * NTHR] : 0;
      #pragma unroll
      for (int i = 0; i < 4; i++) if (k + i * NTHR < n) sbuf[k + i * NTHR] = v[i];
    }""")
# (c) atomic-free scatter
rep("""    if (packed) {   // atomic-free scatter: the warp's bucket base + the packed rank
      #pragma unroll 4
      for (int k = warp * 32 + lane; k < ns; k += NTHR) { const int v = raw[k], e = v & 0x3fffff; sbuf[wh[e >> bsh] + ((unsigned)v >> 22)] = e; }
    } else {""",
"""    if (packed) {   // atomic-free scatter: the warp's bucket base + the packed rank
      constexpr int SB = 8;
      #pragma unroll 1
      for (int k = warp * 32 + lane; k < ns; k += SB * NTHR) {
        int v[SB], a[SB];
        #pragma unroll
        for (int i = 0; i < SB; i++) v[i] = (k + i * NTHR < ns) ? raw[k + i * NTHR] : -1;
        #pragma unroll
        for (int i = 0; i < SB; i++) a[i] = v[i] != -1 ? wh[(v[i] & 0x3fffff) >> bsh] + ((unsigned)v[i] >> 22) : 0;
        #pragma unroll
        for (int i = 0; i < SB; i++) if (v[i] != -1) sbuf[a[i]] = v[i] & 0x3fffff;
      }
    } else {""")
open(dst, "w").write(s)
print("wrote", dst)
