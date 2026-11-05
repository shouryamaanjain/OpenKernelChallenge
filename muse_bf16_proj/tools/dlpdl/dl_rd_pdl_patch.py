# Patch for muse_decode_layer's embedded rd copy (UK_SRC), from muse_bf16_proj (Nov 4):
#   python3 dl_rd_pdl_patch.py <in.py> <out.py>      (reads <in.py> read-only, writes <out.py>)
# rd code word bits 60-62 = v (host + OPT bits 17-19; unused by the layer's code_opt):
#   v = 0: unchanged (plain launch, LAYER_WAIT is a no-op because RDX launches had no PDL attribute)
#   v >= 1: the RDX cs == 1 launch gets cudaLaunchAttributeProgrammaticStreamSerialization, so the kernel's existing
#           pre-wait prologue (CP ring issue / first ST W loads, escape records) overlaps the predecessor's tail and
#           LAYER_WAIT() (already in the kernel, before the first x load) orders the x reads
#   v >= 2: + lane 0 of every warp issues cp.async.bulk.prefetch.L2 of 2^(v-2) units (RT * UB bytes each: the units the
#           pre-wait prologue does not load itself, from unit 0 when LAYER_WAIT precedes the first load; ERI unit 0 = wl0;
#           the same addresses the main loop loads) BEFORE LAYER_WAIT: weights do not depend on the predecessor
# H100 (scratch/dlpdl/pdl_test.py, pooler N 4096 K 8192, RDX(1, 1, 16, 1, 8, 741+VE+LEAN), 3 us PDL predecessor,
# cold L2; rd increment over the predecessor-only graph): T=1 v0 17.86 | v1 17.50 | v3 16.35 | v4 17.02 | v5 16.96 us;
# T=8 v0 17.89 | v1 17.60 | v3 16.54 | v4 17.34. Standalone (no predecessor) v3 costs +0.0..+0.3 us, v4 / v5 +1.3 / +4.
# Race check (scratch/dlpdl/pdl_race.py: predecessor writes x at its end; v1 / v3 / v4 == v0 bitwise, eager + graph,
# m 1 / 8, 20 reps): PASS. Only cs == 1 RDX launches get PDL (cluster launches unchanged).
# Every replacement is anchored and asserted unique. Add RDX(...) entries with the new words to RD_XLIST yourself.
import sys


def patch_uk(s):
    def sub1(old, new):
        nonlocal s
        c = s.count(old)
        assert c == 1, (c, old[:100])
        s = s.replace(old, new)
    # 1. code bits 60-62 -> OPT bits 17-19
    sub1("| (int)(((c >> 53) & 1) << 30); }",
         "| (int)(((c >> 53) & 1) << 30) | (int)(((c >> 60) & 7) << 17); }")
    # 2. the prefetch flag
    sub1("constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && XJ == 0 && !(OPT & 512);\n",
         "constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && XJ == 0 && !(OPT & 512);\n"
         "constexpr int PDLV = (OPT >> 17) & 7;   // bf16_proj dl_rd_pdl_patch: 1 = PDL launch, >= 2 = + L2 prefetch\n")
    # 3. the L2 prefetch, right before the existing pre-wait W issue / LAYER_WAIT
    sub1("if constexpr (CP > 0) {\n#pragma unroll\nfor (int c = 0; c < CP; c++) {\nif (c < nu) issue_w(c);",
         "if constexpr (PDLV >= 2) {   // weights do not depend on the predecessor: warm L2 before LAYER_WAIT\n"
         "if (lane == 0) {\n"
         "const int n0_ = CP > 0 ? CP : (XJ ? ST : 0), n1_ = n0_ + (1 << (PDLV - 2));   // units the pre-wait prologue does not load itself\n"
         "for (int n = n0_; n < n1_ && n < nu; n++)\n"
         "asm volatile(\"cp.async.bulk.prefetch.L2.global [%0], %1;\" :: \"l\"(((F11R || ERI) && n == 0) ? wl0 : wl + (size_t)n * sstride), \"r\"((uint32_t)(RT * UB)) : \"memory\");\n"
         "}\n"
         "}\n"
         "if constexpr (CP > 0) {\n#pragma unroll\nfor (int c = 0; c < CP; c++) {\nif (c < nu) issue_w(c);")
    # 4. RDX cs == 1 launch: PDL attribute when PDLV >= 1
    sub1("if (cs == 1) { if (g_uk_carve < 0) { kf<<<strips / wr_, wk * wr_ * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; }",
         "if (cs == 1 && ((opt_ >> 17) & 7)) { cudaLaunchConfig_t lp_ = {}; lp_.gridDim = dim3((unsigned)(strips / wr_)); lp_.blockDim = dim3(wk * wr_ * 32); lp_.dynamicSmemBytes = smem; lp_.stream = st; cudaLaunchAttribute ap_[2]; ap_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; ap_[0].val.programmaticStreamSerializationAllowed = 1; lp_.attrs = ap_; lp_.numAttrs = 1; if (g_uk_carve >= 0) { ap_[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; ap_[1].val.sharedMemCarveout = (unsigned)g_uk_carve; lp_.numAttrs = 2; } cudaLaunchKernelEx(&lp_, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; } \\\n"
         "if (cs == 1) { if (g_uk_carve < 0) { kf<<<strips / wr_, wk * wr_ * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; }")
    return s


if __name__ == "__main__":
    SRC, DST = sys.argv[1], sys.argv[2]
    t = open(SRC).read()
    a = t.index('UK_SRC = r"""') + len('UK_SRC = r"""'); b = t.index('"""', a)
    n0 = len(t.encode())
    t = t[:a] + patch_uk(t[a:b]) + t[b:]
    open(DST, "w").write(t)
    print(f"{SRC} -> {DST}: {n0} -> {len(t.encode())} bytes (+{len(t.encode()) - n0})")
