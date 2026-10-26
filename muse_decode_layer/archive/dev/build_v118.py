"""v118 = v117 + L2 lookahead for MoE W units: the producer issues cp.async.bulk.prefetch.tensor (L2) for the weights
of the stages g_wpf ahead of the one it loads. A W stage is 18 KB, so the 4-slot ring kept only 72 KB of a W unit's
weights in flight (an A unit: 4 x 36 KB); under a DRAM loaded by the A units, W units streamed at about half the A units'
rate per SM (H100 trace, d32: a W13 unit 49 us vs 32 A units' worth of time). knob: g_wpf (0 = off)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v117.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v118.py"
WPF = int(sys.argv[3]) if len(sys.argv) > 3 else 8
src = open(SRC).read()


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:120])
    return s.replace(old, new)


src = rep(src, """__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {""",
          """// L2 prefetch of one box of a 3-D tensor map (no shared memory, no completion tracking)
__device__ __forceinline__ void tma_prefetch3(const CUtensorMap* tm, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" ::"l"(tm), "r"(c0), "r"(c1), "r"(c2)
               : "memory");
}
__device__ int g_wpf = __WPF__;   // W units: stages of L2 lookahead past the ring
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {""".replace("__WPF__", str(WPF)))
src = rep(src, """    const int kg = w ? wkg(d.nv) : 1;
    for (int st = 0; st < (w ? wstages(d.nv) : 1); st++, n++) {""",
          """    const int kg = w ? wkg(d.nv) : 1;
    const int nst = w ? wstages(d.nv) : 1;
    int pfn = NSLOT;   // next W stage to prefetch into L2 (stages 0 .. NSLOT - 1 go straight into the ring)
    const int wpf = w ? g_wpf : 0;
    for (int st = 0; st < nst; st++, n++) {""")
src = rep(src, """        tma_load3_ef(dst, ph == 0 ? tm1 : tm2, 0, st, d.e * (ph == 0 ? NMT1 : NMT2) + d.mt, full, pol);
      }""", """        tma_load3_ef(dst, ph == 0 ? tm1 : tm2, 0, st, d.e * (ph == 0 ? NMT1 : NMT2) + d.mt, full, pol);
        // L2 lookahead: the ring holds only NSLOT 18 KB stages of a W unit, too few bytes in flight under a loaded
        // DRAM; request the weights of the stages up to wpf ahead now, so their ring loads hit L2
        for (; pfn < nst && pfn <= st + wpf; pfn++)
          tma_prefetch3(ph == 0 ? tm1 : tm2, 0, pfn, d.e * (ph == 0 ? NMT1 : NMT2) + d.mt);
      }""")
src = re.sub(r'"muse_layer_v117(_attn|_moe|_pj)?"', lambda m: f'"muse_layer_v118{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
