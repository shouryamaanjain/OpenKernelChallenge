# p444: decode full hidden sort as runtime choices: HS_MAXN 12288 (decode32 full can take it), HIDDEN_SORT_BATCHES selects the
# batches (default (16,) = v416 behaviour), HS_HSU (tiles streamed in position order) passed in p.bshift bits 8..15 (0 -> 16),
# sorter loads unrolled 32 (histogram) / 16 (scatter) so a 10.7K-entry chunk is sorted before the hand-off.
# usage: p444.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:140])
    s = s.replace(a, b)
rep("constexpr int HS_MAXN = 6144;", "constexpr int HS_MAXN = 12288;")
# runtime HSU: hsu_ = (p.bshift >> 8) ? : HSU; the bucket shift is p.bshift & 255
rep("""      const int k0 = min(HSU * TILE, ns);""", """      const int hsu_ = (p.bshift >> 8) ? (p.bshift >> 8) : HSU;
      const int k0 = min(hsu_ * TILE, ns);""")
rep("""      const int bsh = p.bshift;
      #pragma unroll 8
      for (int kk = k0 + st; kk < ns; kk += NTHR) {
        const int pos = p0_ + kk;
        atomicAdd(&hs[(pos < maxpos_ ? __ldg(ptab + pos) : 0) >> bsh], 1);
      }""", """      const int bsh = p.bshift & 255;
      #pragma unroll 32
      for (int kk = k0 + st; kk < ns; kk += NTHR) {
        const int pos = p0_ + kk;
        atomicAdd(&hs[(pos < maxpos_ ? __ldg(ptab + pos) : 0) >> bsh], 1);
      }""")
rep("""      #pragma unroll 8
      for (int kk = k0 + st; kk < ns; kk += NTHR) {
        const int pos = p0_ + kk;
        const int e = pos < maxpos_ ? __ldg(ptab + pos) : 0;
        sbuf_[atomicAdd(&hs[e >> bsh], 1)] = e;
      }""", """      #pragma unroll 16
      for (int kk = k0 + st; kk < ns; kk += NTHR) {
        const int pos = p0_ + kk;
        const int e = pos < maxpos_ ? __ldg(ptab + pos) : 0;
        sbuf_[atomicAdd(&hs[e >> bsh], 1)] = e;
      }""")
# main warps: hand-off at the runtime HSU
rep("""    else if (HS && it + 2 * STAGES - 1 >= HSU) {   // sorted tiles: entries from the sorter warps
      if (it + 2 * STAGES - 1 == HSU && HSU < ntiles) named_bar(14, 2 * NTHR);""", """    else if (HS && it + 2 * STAGES - 1 >= ((p.bshift >> 8) ? (p.bshift >> 8) : HSU)) {   // sorted tiles: entries from the sorter warps
      const int hsu_ = (p.bshift >> 8) ? (p.bshift >> 8) : HSU;
      if (it + 2 * STAGES - 1 == hsu_ && hsu_ < ntiles) named_bar(14, 2 * NTHR);""")
# the other users of p.bshift (sorted mode) take the low byte
rep("    const int bsh = p.bshift;\n    #pragma unroll 4\n    for (int k = warp * 32 + lane; k < ns; k += NTHR) atomicAdd(&wh[raw[k] >> bsh], 1);",
    "    const int bsh = p.bshift & 255;\n    #pragma unroll 4\n    for (int k = warp * 32 + lane; k < ns; k += NTHR) atomicAdd(&wh[raw[k] >> bsh], 1);")
rep("    for (int k = tid; k < ns; k += NTHR) atomicAdd(&hist[raw[k] >> p.bshift], 1);",
    "    for (int k = tid; k < ns; k += NTHR) atomicAdd(&hist[raw[k] >> (p.bshift & 255)], 1);")
rep("    for (int k = tid; k < ns; k += NTHR) { const int e = raw[k]; sbuf[atomicAdd(&hist[e >> p.bshift], 1)] = e; }",
    "    for (int k = tid; k < ns; k += NTHR) { const int e = raw[k]; sbuf[atomicAdd(&hist[e >> (p.bshift & 255)], 1)] = e; }")
# host: HSU from pt_prefetch bits 47..54
rep("    const int64_t tp = k_cache.size(0); int sh = 0; while ((tp >> sh) >= (l1s == 3 ? 256 : 32)) sh++; p.bshift = sh;",
    "    const int64_t tp = k_cache.size(0); int sh = 0; while ((tp >> sh) >= (l1s == 3 ? 256 : 32)) sh++; p.bshift = sh | (int)(((pt_prefetch >> 47) & 255) << 8);")
# python flags
rep("HIDDEN_SORT = True      # ... sorted by 4 extra sorter warps while the first HSU tiles stream in position order\n",
    "HIDDEN_SORT = True      # ... sorted by 4 extra sorter warps while the first HSU tiles stream in position order\n"
    "HIDDEN_SORT_BATCHES = (16,)   # ... for these batch sizes (decode32 full: up-front sort unless listed)\n"
    "HS_HSU = 0              # tiles streamed in position order before the sorted ones (0 = the kernel's HSU, 16)\n")
rep("                  | (67108864 if (length == 1 and not cfg[\"window\"] and SORT_L1 and HIDDEN_SORT) else 0)\n",
    "                  | (67108864 if (length == 1 and not cfg[\"window\"] and SORT_L1 and HIDDEN_SORT and batch in HIDDEN_SORT_BATCHES) else 0)\n"
    "                  | ((HS_HSU & 255) << 47 if (length == 1 and not cfg[\"window\"]) else 0)\n")
open(dst, "w").write(s)
print("wrote", dst)
