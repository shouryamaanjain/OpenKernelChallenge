# Apply the attn8g barrier-init fix to a submission: plain inits spread over the gatherer warp's lanes, one fenced init
# (the cluster-scope rxbar). usage: patch_attn8g_inits.py src dst modname
import sys
src, dst, mod = sys.argv[1:4]
s = open(src).read()
k0 = s.index("__global__ void __launch_bounds__(NTG, 1) attn8g_kernel(Params p, int chunk) {")
old = """  if (tid == 0) {
    for (int i = 0; i < H_ST; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 1); }
    for (int i = 0; i < H_NVT; i++) mbar_init(vtfull0 + 8 * i, 4);
    for (int i = 0; i < H_NVL; i++) mbar_init(vlfree0 + 8 * i, 4);
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
"""
new = """  if (tid < 32) {   // the gatherer's first warp: CTA-local barriers by plain inits spread over its lanes (the gatherer's
    // bar.sync 4 and the prologue's end publish them); only the cluster-scope transaction barrier is fenced (one lane)
    for (int i = tid; i < H_ST; i += 32) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\\n" :: "r"(kfull0 + 8 * i) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\\n" :: "r"(empty0 + 8 * i) : "memory");
    }
    for (int i = tid; i < H_NVT; i += 32) asm volatile("mbarrier.init.shared::cta.b64 [%0], 4;\\n" :: "r"(vtfull0 + 8 * i) : "memory");
    for (int i = tid; i < H_NVL; i += 32) asm volatile("mbarrier.init.shared::cta.b64 [%0], 4;\\n" :: "r"(vlfree0 + 8 * i) : "memory");
    if (tid == 0) {
      mbar_init(rxbar, 1);
      mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
    }
  }
"""
i = s.index(old, k0)
assert i < s.index("attn8g3_kernel(Params p, int chunk) {", k0)
s = s[:i] + new + s[i + len(old):]
import re
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')
open(dst, "w").write(s)
print("ok", dst)
