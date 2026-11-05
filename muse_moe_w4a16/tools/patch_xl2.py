"""Patch (after tools/patch_xrel.py) the external WGS kernel with OKC_XL2 (off unless -DOKC_XL2=1|2): the weight
producer's L2 hint for the stages of an expert split into several fat jobs (more than FT_T tokens) is EVICT_NORMAL (1)
or EVICT_LAST (2) instead of EVICT_FIRST, so the expert's other chunk(s), which stream the same weight stages at other
times on other CTAs, hit L2 instead of re-reading DRAM (a v32 hot expert of 65-128 tokens is read twice: +28 MB).

usage: python tools/patch_xl2.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


old = '''      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");'''
new = '''      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
#if OKC_XL2
      // an expert split into several fat jobs: its chunks stream the same weight stages at other times (other CTAs)
      const bool xl2_multi = j < S.njF && ((j + 1 < S.njF && S.jE[j + 1] == S.jE[j]) || (j > 0 && S.jE[j - 1] == S.jE[j]));
      const unsigned long long xl2_pol = xl2_multi ? (OKC_XL2 == 2 ? 0x14F0000000000000ull : 0x1000000000000000ull) : 0x12F0000000000000ull;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)), "l"(xl2_pol) : "memory");
#else
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#endif'''
rep(old, new)
rep("#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n", "#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n#ifndef OKC_XL2\n#define OKC_XL2 0\n#endif\n")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
