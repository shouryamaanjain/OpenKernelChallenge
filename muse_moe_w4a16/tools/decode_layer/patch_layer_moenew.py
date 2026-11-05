"""Port of two bitwise-identical A-path improvements from muse_moe_w4a16 into the decode layer's T 2-16 MoE
(MOE_SRC, module muse_layer_v287_moe), gated on -DMOENEW, which _moe_flags adds for _MOEX bit 128 on the DBG_NOW
(A-only, b = 8 / 16) builds. Without the bit every build is byte-identical to the input file.
  PACKSC (A loop): rows g / g+8's scales of a 4-k-step group as one bf16x2 (PRMT + IMAD with an opaque x16), the
         dequant multiplies broadcast a half (HMUL2 .H0_H0 / .H1_H1): same products as scale2 x2 + mul.rn.bf16x2.
  MPL2 (MPASS builds): A units of an expert with several column passes (S.nche > 1) stream with evict_normal, so the
         other pass's copy of each unit hits L2. Cache policy only.
usage: python tools/patch_layer_moenew.py in.py out.py"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index('MOE_SRC = r"""')
b = s.index('"""', a + len('MOE_SRC = r"""'))
cu = s[a:b]


def rep(text, old, new, n=1):
    assert text.count(old) == n, (old[:70], text.count(old))
    return text.replace(old, new)


# 1. PACKSC helpers after the original dequant
old_dq = """a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
"""
new_dq = old_dq + """#ifdef MOENEW
// MOENEW / PACKSC (muse_moe_w4a16): rows g / g+8's scales as one bf16x2; HMUL2 broadcasts a half (bitwise = scale2 x2)
__device__ __forceinline__ uint32_t scale2p(uint32_t word, int byte, uint32_t k16) {
return __byte_perm(word, 0, 0x4040u | byte | ((byte + 1) << 8)) * k16 + 0x70007000u;
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void dequant_p(uint32_t q, uint32_t Sp, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
a0 = bmul2l(q & 0x81C081C0u, Sp);
a1 = bmul2h(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sp);
a2 = bmul2l(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sp);
a3 = bmul2h(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sp);
}
#endif
"""
cu = rep(cu, old_dq, new_dq)
# 2. stage_mma: the packed scale
old_sm = """const unsigned char* piece = st_smem + warp * 4 * GRAN;
float acc2[4] = {0.f, 0.f, 0.f, 0.f};
"""
new_sm = old_sm + """#ifdef MOENEW
const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16: the multiply stays one IMAD)
#endif
"""
cu = rep(cu, old_sm, new_sm)
old_sc = """const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
for (int s = 0; s < 4; s++) {
uint32_t a0, a1, a2, a3;
dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
"""
new_sc = """#ifdef MOENEW
const uint32_t Sp = scale2p(sw, jj * 2, k16);
#else
const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#endif
#pragma unroll
for (int s = 0; s < 4; s++) {
uint32_t a0, a1, a2, a3;
#ifdef MOENEW
dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
#else
dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
#endif
"""
cu = rep(cu, old_sc, new_sc)
# 3. MPL2: the A unit's weight copy
old_tma = """mbar_expect_tx(full, STAGE);
tma_load_ef(dst, base, STAGE, full, pol);
"""
new_tma = """mbar_expect_tx(full, STAGE);
#if defined(MOENEW) && defined(MPASS)
// MOENEW / MPL2 (muse_moe_w4a16): an expert with several column passes keeps its units in L2 for the other pass
tma_load_ef(dst, base, STAGE, full, S.nche[d.e] > 1 ? l2_evict_normal() : pol);
#else
tma_load_ef(dst, base, STAGE, full, pol);
#endif
"""
cu = rep(cu, old_tma, new_tma)
s = s[:a] + cu + s[b:]
# 4. the knob: _MOEX bit 128 -> -DMOENEW on the A-only builds
old_fl = """    if (x & 16) and "-DDBG_NOW" not in f:
        f = f + ["-DWSTEP8"]
    return f
"""
new_fl = """    if (x & 16) and "-DDBG_NOW" not in f:
        f = f + ["-DWSTEP8"]
    if (x & 128) and "-DDBG_NOW" in f:
        f = f + ["-DMOENEW"]  # muse_moe_w4a16 PACKSC + MPL2 port (bitwise identical); off by default
    return f
"""
s = rep(s, old_fl, new_fl)
open(dst, 'w').write(s)
print('wrote', dst)
