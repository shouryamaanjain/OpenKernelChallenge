# Layer patch (for the muse-decode-layer session): attention prologue K/V gathers by REGISTER LOADS instead of cp.async.
# Mechanism (H100 microbench, muse_attention_decode/scratch/coresid/l1tma.py): cp.async (LDGSTS) completes in order behind the
# TMA bulk copies in flight on the same SM (a co-resident GEMV's weight stream), and a warp with its own cp.async pending has its
# later loads held too; plain ld.global register loads bypass both.
#   MUSE_A_D1SRL=1 : decode-1 sliding D1S instance (attn_kernel ONEH + D1S): both prologue tiles by ld.global.nc + st.shared
#                    (issued before griddepcontrol.wait; all loads first, then the stores), host bit 57, template RLD = 1.
#   MUSE_A_FXSRL=1 : FXS decode-16 sliding instance (C 8, FB 2): its pre-wait tile 0 the same way, host bit 58.
# Defaults off: every existing instance is byte-identical (RLD = 0); only the attention module is renamed (_rl).
# usage: python3 mk_rl.py /home/ubuntu/okc-work/muse_decode_layer/sub_final55.py out.py
import sys
src = open(sys.argv[1]).read()


def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:100])
    src = src.replace(old, new)


# 1. template parameter
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool SP1 = false, int FB = 0>",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool SP1 = false, int FB = 0, int RLD = 0>")

# 2. helpers (next to the attention module's smem_u32; the first definition in the file is the attention source's)
anchor = "DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n"
i = src.index(anchor)
assert 2500 < src.count("\n", 0, i) < 2800, src.count("\n", 0, i)
helpers = (anchor +
           "DEVI uint4 rld_ldg16(const void* a) { uint4 v; asm volatile(\"ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\\n\" : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w) : \"l\"(a)); return v; }\n"
           "DEVI void rld_sts16(uint32_t a, uint4 v) { asm volatile(\"st.shared.v4.b32 [%0], {%1,%2,%3,%4};\\n\" :: \"r\"(a), \"r\"(v.x), \"r\"(v.y), \"r\"(v.z), \"r\"(v.w) : \"memory\"); }\n")
src = src[:i] + helpers + src[i + len(anchor):]

# 3. the register-load prologue lambda (before patch_new, inside attn_kernel)
pn = "};\nauto patch_new = [&]() {\n"
assert src.count(pn) == 1, src.count(pn)
lam = r"""};
auto prologue_rld = [&]() {   // RLD: the pre-wait tiles' cached K / V rows by register loads (all loads, then the stores);
  constexpr int KN = ONEH ? 2 : 4, NTL = D1S ? 2 : 1;   // new rows: patch_new() after the wait; other positions zero
  uint4 kr[NTL][KN], vr[NTL][KN];
  #pragma unroll
  for (int tl = 0; tl < NTL; tl++) {
    #pragma unroll
    for (int k = 0; k < KN; k++) { kr[tl][k] = make_uint4(0, 0, 0, 0); vr[tl][k] = make_uint4(0, 0, 0, 0); }
    if (tl < ntiles) {
      const int pos0 = p0 + tl * TILE;
      int pg[KN];
      if constexpr (ONEH) { const int2 r2 = *reinterpret_cast<const int2*>(idxr + (tl % (2 * STAGES)) * TILE + 2 * ftk1); pg[0] = r2.x; pg[1] = r2.y; }
      else { const int4 r4 = *reinterpret_cast<const int4*>(idxr + (tl % (2 * STAGES)) * TILE + 4 * ftk); pg[0] = r4.x; pg[1] = r4.y; pg[2] = r4.z; pg[3] = r4.w; }
      #pragma unroll
      for (int k = 0; k < KN; k++) {
        const int tk = ONEH ? ftk1 + 32 * k : ftk + 16 * k, pos = pos0 + tk, cc = ONEH ? fc1 : fc;
        if (pos < s && pos < maxpos && pg[k] >= 0) {
          const long long row = ((long long)pg[k] << psh) + (pos & page_mask);
          kr[tl][k] = rld_ldg16(kbase + row * row_bytes + cc * 16);
          vr[tl][k] = rld_ldg16(vbase + row * row_bytes + cc * 16);
        }
      }
    }
  }
  #pragma unroll
  for (int tl = 0; tl < NTL; tl++) {
    if (tl < ntiles) {
      const int pos0 = p0 + tl * TILE;
      uint8_t* dst = tiles + (tl % STAGES) * TILE * 256;
      #pragma unroll
      for (int k = 0; k < KN; k++) {
        const int tk = ONEH ? ftk1 + 32 * k : ftk + 16 * k, pos = pos0 + tk, cc = ONEH ? fc1 : fc;
        if (pos >= s && pos < s + L && pos < p1) continue;
        uint8_t* d = dst + tk * 256 + ((cc ^ swz(tk)) << 4);
        rld_sts16(smem_u32(d), kr[tl][k]);
        rld_sts16(smem_u32(d + 128), vr[tl][k]);
      }
    }
  }
};
auto patch_new = [&]() {
"""
src = src.replace(pn, lam)

# 4. the prologue: same number of commit groups (empty) as the cp.async path
rep("for (int tl = 0; tl < (D1S ? 2 : (FB ? 1 : STAGES - 1)); tl++) { issue_gather(tl, false); cp_commit(); }",
    "if constexpr (RLD != 0) { prologue_rld(); for (int tl = 0; tl < (D1S ? 2 : (FB ? 1 : STAGES - 1)); tl++) cp_commit(); }\n"
    "else for (int tl = 0; tl < (D1S ? 2 : (FB ? 1 : STAGES - 1)); tl++) { issue_gather(tl, false); cp_commit(); }")

# 5. host dispatch: D1S (bit 57) and FXS C 8 FB 2 (bit 58)
rep("kern = tcm ? attn_kernel<1, STAGES, true, true, false, true> : attn_kernel<1, STAGES, false, true, false, true>;",
    "kern = tcm ? (((pt_prefetch >> 57) & 1) ? attn_kernel<1, STAGES, true, true, false, true, false, 0, 0, false, 0, 1> : attn_kernel<1, STAGES, true, true, false, true>) : attn_kernel<1, STAGES, false, true, false, true>;")
rep("kern = C == 8 ? (((pt_prefetch >> 47) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2> : attn_kernel<1, 3, true, false, false, false, false, 8, 1, true>)",
    "kern = C == 8 ? (((pt_prefetch >> 47) & 1) ? (((pt_prefetch >> 58) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2, 1> : attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2>) : attn_kernel<1, 3, true, false, false, false, false, 8, 1, true>)")

# 6. python knobs + flags
rep('_A_FXS = int(os.environ.get("MUSE_A_FXS", "4"))',
    '_A_FXS = int(os.environ.get("MUSE_A_FXS", "4"))\n'
    '_A_D1SRL = int(os.environ.get("MUSE_A_D1SRL", "0"))   # D1S prologue K/V by register loads (bit 57; attention-session patch)\n'
    '_A_FXSRL = int(os.environ.get("MUSE_A_FXSRL", "0"))   # FXS d16s pre-wait tile by register loads (bit 58)')
rep("                         | (4194304 if oneh else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])",
    "                         | ((1 << 57) if (_A_D1SRL and L == 1 and window and oneh) else 0)\n"
    "                         | ((1 << 58) if (_A_FXSRL and fxs) else 0)\n"
    "                         | (4194304 if oneh else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])")

# 7. own module name for the attention source only (other modules are byte-identical to the base file)
rep('_ATTN_NAME = "muse_layer_v375_attn_fxs3"', '_ATTN_NAME = "muse_layer_v375_attn_fxs3_rl"')
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2], len(src), "bytes")
