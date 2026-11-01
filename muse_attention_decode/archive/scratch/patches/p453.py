# p453: hidden sort (4 sorter warps) scatter loop batched (8 entries: loads, then atomics, then stores) + optional HS_MAXN
# usage: p453.py SRC DST MODNAME [HS_MAXN]
import sys, re
src, dst, mod = sys.argv[1:4]
hsmax = sys.argv[4] if len(sys.argv) > 4 else None
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:90])
    s = s.replace(old, new)
rep("""      #pragma unroll 8
      for (int kk = k0 + st; kk < ns; kk += NTHR) {
        const int pos = p0_ + kk;
        const int e = pos < maxpos_ ? __ldg(ptab + pos) : 0;
        sbuf_[atomicAdd(&hs[e >> bsh], 1)] = e;
      }""",
"""      #pragma unroll 1
      for (int kk = k0 + st; kk < ns; kk += 8 * NTHR) {
        int e[8], a[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) { const int pos = p0_ + kk + i * NTHR; e[i] = (kk + i * NTHR < ns && pos < maxpos_) ? __ldg(ptab + pos) : 0; }
        #pragma unroll
        for (int i = 0; i < 8; i++) a[i] = kk + i * NTHR < ns ? atomicAdd(&hs[e[i] >> bsh], 1) : 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) if (kk + i * NTHR < ns) sbuf_[a[i]] = e[i];
      }""")
if hsmax:
    rep("constexpr int HS_MAXN = 6144;", f"constexpr int HS_MAXN = {hsmax};")
open(dst, "w").write(s)
print("wrote", dst)
