# s-first in attn8g3: the length (and scales) load before the gatherer thread's 49 serial barrier inits, so it is in
# flight during them (H200 probe17: the gatherer's first page-table issue waits for s at ~1.28 us). Port of v263d.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("__global__ void __launch_bounds__(512, 1) attn8g3_kernel"); z = s.index("def _module():")
k = s[a:z]
old_hdr = "  // ---- 1. barriers (the gatherer's first thread, before any load: CTA-local barriers need no cluster fence), loads\n"
old_s = "  const int s = __ldg(p.seq_lens + b);\n  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);\n"
assert k.count(old_hdr) == 1 and k.count(old_s) == 1
k = k.replace(old_s, "")
k = k.replace(old_hdr, "  // ---- 1. barriers (the gatherer's first thread: CTA-local barriers need no cluster fence), loads; the length first (in\n"
              "  // flight during the inits: the gatherer's sliding-window page-table requests wait for it)\n" + old_s)
s = s[:a] + k + s[z:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
