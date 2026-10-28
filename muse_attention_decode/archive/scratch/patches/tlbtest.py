# TLB hypothesis test (TIMING ONLY): attn_kernel ONEH (decode1 sliding) CTAs prefetch one line per 2 MB of the K and V
# caches at entry (pool size estimated as B * max_pages pages of page_size rows), before the length arrives.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p, int chunk) {")
old = """  if (p.pt_prefetch) {   // page-table row into L2 while the length is in flight (small batches)
    const int nl = (p.max_pages * 4 + 127) / 128;"""
new = """  if (ONEH && tid < 64) {   // TLB test: one line per 2 MB of the K / V caches
    const size_t pool = (size_t)p.B * p.max_pages * ((size_t)1 << p.page_shift) * row_bytes;
    const size_t npg = (pool + (2u << 20) - 1) >> 21;
    for (size_t pg = (size_t)q * 32 + (tid & 31); pg < npg; pg += (size_t)nparts * 32)
      asm volatile("prefetch.global.L2 [%0];\\n" :: "l"((tid < 32 ? p.k_cache : p.v_cache) + (pg << 21)));
  }
  if (p.pt_prefetch) {   // page-table row into L2 while the length is in flight (small batches)
    const int nl = (p.max_pages * 4 + 127) / 128;"""
assert s.count(old) == 1
s = s.replace(old, new)
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
