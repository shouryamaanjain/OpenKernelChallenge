"""Patch an OKC_CSC external WGS kernel (tools/patch_xcsc.py output) with OKC_CSCX (on with OKC_CSC): a third
producer-side warp (the expander, threads NT + 64 .. NT + 95) expands each weight stage's scale nibbles and patches
its exceptions in place into the stage's 4 KB scale area ([warpgroup][warp][lane][8 B], the layout the uncompressed
consumers read), then its 32 lanes arrive on the slot's "expanded" barrier (BW_X + slot); the consumers wait on that
barrier instead of the weights-full barrier and load their 8 scale bytes as before (no per-stage patch work on the
consumer warps: on the A path the consumer-side patch cost 1.5-4%). Exception block (256 B): u16 count, pad to 16 B,
then up to 120 u16 entries = stage position (12 bits: (warp16 * 32 + lane) * 8 + byte) | (e4m3 exponent field - 8)
(3 bits) << 12; the mantissa stays in the nibble (0x68 + m expands to a byte whose low 3 bits are m).
usage: python tools/patch_xcscx.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]
pre, post = full[:_a], full[_b:]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt or (cnt is None and n >= 1), (n, old[:200])
    src = src.replace(old, new)


def prep(old, new, cnt=1):
    global post
    n = post.count(old)
    assert n == cnt, (n, old[:200])
    post = post.replace(old, new)


rep("#ifndef OKC_CSC\n#define OKC_CSC 0\n#endif\n",
    "#ifndef OKC_CSC\n#define OKC_CSC 0\n#endif\n#ifndef OKC_CSCX\n#define OKC_CSCX OKC_CSC  // CSC scales expanded by a producer-side warp\n#endif\n")
if "constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);" in src:
    rep("constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);",
        "constexpr int NTL = NT + (OKC_WGS ? 64 + (OKC_CSCX ? 32 : 0) : OKC_WS ? 32 : 0);")
else:  # XREL chain: + the release warp
    rep("constexpr int NTL = NT + (OKC_WGS ? (OKC_XREL ? 96 : 64) : OKC_WS ? 32 : 0);",
        "constexpr int NTL = NT + (OKC_WGS ? (OKC_XREL ? 96 : 64) + (OKC_CSCX ? 32 : 0) : OKC_WS ? 32 : 0);")
rep("static_assert(BX_E + WGS_NX <= 24, \"WGS barriers\");",
    "constexpr int BW_X = BX_E + WGS_NX;  // CSCX: weights slot expanded (the expander's 32 lanes)\n"
    "constexpr int BW_S = BW_X + WGS_NS;  // CSCX: the stage's compressed scales landed (their own bulk copy)\n"
    "static_assert(BX_E + WGS_NX + (OKC_CSCX ? 2 * WGS_NS : 0) <= 24, \"WGS barriers\");")
rep("    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);\n",
    "    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);\n"
    "#if OKC_CSCX\n    for (int k = 0; k < WGS_NS; ++k) { mbar_init(S.bars + BW_X + k, 32); mbar_init(S.bars + BW_S + k, 1); }\n#endif\n")
rep("    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n",
    "    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n"
    "#if OKC_CSCX\n    else if (tid >= NTL - 32) wgs_expander(p, S, reinterpret_cast<unsigned char*>(xbuf));  // the last warp\n#endif\n")
# consumers: wait for the expanded slot, read the scale words from the expanded area
rep("    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);\n",
    "    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);\n"
    "    if (OKC_CSCX) wgs_wait(S.bars + BW_X + ws, (uint32_t)(seq / WGS_NS) & 1u, 5000000 + seq);  // scales expanded\n")
rep("#if OKC_CSC\n"
    "    const uint2 scs = wgs_csc_scales(reinterpret_cast<const unsigned char*>(ring) + ws * UNIT_BYTES, cscr, wg * 4 + wp, lane);\n"
    "#else\n",
    "#if OKC_CSCX\n"
    "    const uint2 scs = *reinterpret_cast<const uint2*>(reinterpret_cast<const unsigned char*>(ring) + ws * UNIT_BYTES + 32768 + ((wg * 4 + wp) * 32 + lane) * 8);\n"
    "#elif OKC_CSC\n"
    "    const uint2 scs = wgs_csc_scales(reinterpret_cast<const unsigned char*>(ring) + ws * UNIT_BYTES, cscr, wg * 4 + wp, lane);\n"
    "#else\n")
rep("#if OKC_CSC\n  // this warp's 256-B patch scratch: the free tails of the ring slots hold 7 each\n",
    "#if OKC_CSC && !OKC_CSCX\n  // this warp's 256-B patch scratch: the free tails of the ring slots hold 7 each\n")
# the expander (after the weight producer)
expander = r"""#if OKC_CSCX
// a support warp's wait: try_wait with a suspend-time hint, so the expander sleeps instead of polling beside the
// consumer warps of its SM sub-partition
__device__ __forceinline__ void mbar_wait_sh(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAITSH_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n @!p bra WAITSH_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity), "n"(1000000) : "memory");
}
// CSCX expander warp: for every weight stage of this CTA (the producer's order), once it landed: its nibbles and
// exception entries become the 4 KB of e4m3 scale bytes the consumers read, in place; then all lanes arrive on BW_X
__device__ void wgs_expander(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // this CTA's stage ranges are ready
  const int lane = threadIdx.x & 31;
  int ws = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int ns = S.wgr[2 * pb + 1] - S.wgr[2 * pb];
#pragma unroll 1
    for (int i = 0; i < ns; ++i) {
      mbar_wait_sh(S.bars + BW_S + ws, wph);  // the compressed scales (the codes may still be landing)
      unsigned char* st = ring + ws * UNIT_BYTES + 32768;
      // lane L: consumer warp L / 2, its lanes 16 (L % 2) .. + 15: 64 B of nibble words in, 128 B of scale words out
      const uint4* src = reinterpret_cast<const uint4*>(st + lane * 64);
      uint4 q[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) q[k] = src[k];
      const uint2 ex = *reinterpret_cast<const uint2*>(st + 2048 + lane * 8);  // entries 4 lane - 8 .. (header: lanes 0-1)
      const int cnt = __shfl_sync(0xffffffffu, (int)(ex.x & 0xFFFFu), 0);
      __syncwarp();
      uint4* dst = reinterpret_cast<uint4*>(st + lane * 128);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t v0 = q[k].x, v1 = q[k].y, v2 = q[k].z, v3 = q[k].w;
        dst[2 * k] = make_uint4((v0 & 0x0F0F0F0Fu) + 0x68686868u, ((v0 >> 4) & 0x0F0F0F0Fu) + 0x68686868u,
                                (v1 & 0x0F0F0F0Fu) + 0x68686868u, ((v1 >> 4) & 0x0F0F0F0Fu) + 0x68686868u);
        dst[2 * k + 1] = make_uint4((v2 & 0x0F0F0F0Fu) + 0x68686868u, ((v2 >> 4) & 0x0F0F0F0Fu) + 0x68686868u,
                                    (v3 & 0x0F0F0F0Fu) + 0x68686868u, ((v3 >> 4) & 0x0F0F0F0Fu) + 0x68686868u);
      }
      __syncwarp();
      if (lane >= 2) {
        const uint32_t e4[4] = {ex.x & 0xFFFFu, ex.x >> 16, ex.y & 0xFFFFu, ex.y >> 16};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (4 * lane - 8 + k < cnt) {
            unsigned char* b = st + (e4[k] & 4095u);
            *b = (unsigned char)(((8u + (e4[k] >> 12)) << 3) | (*b & 7u));
          }
        }
      }
      __syncwarp();
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(S.bars + BW_X + ws)) : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
#endif
"""
# the weight producer: scales (2,304 B) on BW_S first, then the 32 KB of codes on BW_F
rep("      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" ::\"r\"(smem_u32(bar)), \"r\"(WGS_GB) : \"memory\");\n",
    "#if OKC_CSCX\n"
    "      {\n"
    "        const uint32_t sbar = smem_u32(S.bars + BW_S + ws);\n"
    "        asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" ::\"r\"(sbar), \"r\"(WGS_GB - 32768) : \"memory\");\n"
    "        asm volatile(\"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n\"\n"
    "                     ::\"r\"(smem_u32(ring + ws * UNIT_BYTES + 32768)), \"l\"(src + 32768), \"r\"(WGS_GB - 32768), \"r\"(sbar) : \"memory\");\n"
    "      }\n"
    "      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" ::\"r\"(smem_u32(bar)), \"r\"(32768) : \"memory\");\n"
    "#else\n"
    "      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" ::\"r\"(smem_u32(bar)), \"r\"(WGS_GB) : \"memory\");\n"
    "#endif\n", None)
rep("\"l\"(src), \"r\"(WGS_GB)", "\"l\"(src), \"r\"(OKC_CSCX ? 32768 : WGS_GB)", None)
anchor = "// x producer: one bulk copy per stage (lane 0)"
assert src.count(anchor) == 1
src = src.replace(anchor, expander + anchor)
# python: stage-global entries (u16 count, entries from byte 16)
prep("XCSC_CAP = (256 - 32) // 2\n", "XCSC_CAP = (256 - 16) // 2\n")
prep("    v = torch.where(inwin, sb - 0x68, torch.zeros_like(sb))\n",
     "    v = torch.where(inwin, sb - 0x68, sb & 7)  # CSCX: an exception keeps its mantissa in the nibble\n")
prep("    ent = (lane * 8 + word * 4 + byte) | ((sb - 0x40) << 8)\n",
     "    w16 = torch.arange(16, device=dev).view(1, 4, 4, 1, 1, 1)\n"
     "    ent = ((w16 * 32 + lane) * 8 + word * 4 + byte) | (((sb >> 3) - 8) << 12)  # CSCX: stage position | exponent - 8\n")
prep("    excb[:, :17] = starts.clamp(max=255).to(torch.uint8)\n",
     "    excb[:, 0] = (tot.clamp(max=XCSC_CAP) & 255).to(torch.uint8)\n    excb[:, 1] = (tot.clamp(max=XCSC_CAP) >> 8).to(torch.uint8)\n")
prep("    off = 32 + 2 * idx_in[keep]\n", "    off = 16 + 2 * idx_in[keep]\n")
open(sys.argv[2], "w").write(pre + src + post)
print("patched ->", sys.argv[2])
