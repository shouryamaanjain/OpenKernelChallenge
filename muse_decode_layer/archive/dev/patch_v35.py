"""sub_v35 = sub_v33 + weight streams with an L2 evict_first policy (wgemm/wgemmc bulk copies, moe producer TMAs), so
streamed weights stop evicting kernel code and small activations from L2 within a replay."""
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v33.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v35.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


for a in ("", "_attn", "_moe", "_moetr", "_moetr2"):
    s = s.replace(f'"muse_layer_v33{a}"', f'"muse_layer_v35{a}"')
# main module: weight bulk copies (wgemm / wgemmc only) evict_first
i = s.index("DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {")
j = s.index("}\n", i) + 2
s = s[:i] + '''DEV uint64_t pol_evict_first() {
    uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
// weight streams: evict_first, so they do not push kernel code and small activations out of L2
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol_evict_first()) : "memory");
}
''' + s[j:]
# moe kernel: producer weight loads
sub1("""__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {""",
     """__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {""")
sub1("        tma_load(dst, base, STAGE, full);\n", "        tma_load_ef(dst, base, STAGE, full);\n")
sub1("          tma_load(dst + i * kg * GRAN, base + ((size_t)i * 32 + st * kg) * GRAN, kg * GRAN, full);\n",
     "          tma_load_ef(dst + i * kg * GRAN, base + ((size_t)i * 32 + st * kg) * GRAN, kg * GRAN, full);\n")
open(OUT, "w").write(s)
print("wrote", OUT)
