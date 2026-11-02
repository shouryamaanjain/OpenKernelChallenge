# v494 = v493 + lean1s / lean8s VAR bit 2048: TLB warm-up -- right after the length load, each CTA's first threads issue one
# prefetch.global.L2 per 2 MB of the K and V pools (B * max_pages rows of Hkv * 64 bytes), so the gathers' address translations
# are warm when the page-table entries arrive.
src = open("sub_v493.py").read()
def rep(a, b, cnt=1):
    global src
    assert src.count(a) == cnt, (a[:90], src.count(a))
    src = src.replace(a, b)
rep('muse_attn_v493', 'muse_attn_v494', src.count('muse_attn_v493'))
helper = """DEVI void tlb_warm(const Params& p, int nb, int hkv, int tid) {   // one L2 prefetch per 2 MB page of the K and V pools
  const size_t bytes = (size_t)nb * p.max_pages * hkv * 64;
  const int npg = (int)((bytes + (2u << 20) - 1) >> 21);
  if (tid < 2 * npg) {
    const uint8_t* base = (tid & 1) ? p.v_cache : p.k_cache;
    asm volatile("prefetch.global.L2 [%0];\\n" :: "l"(base + ((size_t)(tid >> 1) << 21)));
  }
}
DEVI void l2_warm(const void* a, uint32_t bytes) {"""
rep("DEVI void l2_warm(const void* a, uint32_t bytes) {", helper)
# lean8s (first occurrence) and lean1s (second occurrence) of the length load
i0 = src.index("  const int P = __ldg(p.seq_lens + b);")
src = src[:i0] + "  const int P = __ldg(p.seq_lens + b);\n  if (VAR & 2048) tlb_warm(p, 1, p.Hkv, tid);" + src[i0 + len("  const int P = __ldg(p.seq_lens + b);"):]
i1 = src.index("  const int P = __ldg(p.seq_lens + b);", i0 + 80)
src = src[:i1] + "  const int P = __ldg(p.seq_lens + b);\n  if (VAR & 2048) tlb_warm(p, 1, 2, tid);" + src[i1 + len("  const int P = __ldg(p.seq_lens + b);"):]
rep("auto kern = var == 1091 ? lean8s_kernel<1091> : var == 131 ? lean8s_kernel<131> :" if "var == 1091" in src else "auto kern = var == 131 ? lean8s_kernel<131> :",
    "auto kern = var == 2115 ? lean8s_kernel<2115> : var == 131 ? lean8s_kernel<131> :")
rep("auto kern = var == 67 ? lean1s_kernel<67> :", "auto kern = var == 2051 ? lean1s_kernel<2051> : var == 67 ? lean1s_kernel<67> :")
open("sub_v494.py", "w").write(src)
print("ok")
