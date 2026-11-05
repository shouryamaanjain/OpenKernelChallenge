"""Patch the external WGS kernel (var/ext/ext_alygg77*.py chain) with OKC_CSC: losslessly compressed block scales in
the WGS weight copies (bs > 32 in the hybrid). A 36,864-B stage (4 warpgroups x [8 KB codes + 1 KB e4m3 scales])
becomes 35,072 B: the four warpgroups' codes (32 KB, unchanged), each lane's 8 scale bytes as 8 nibbles (2 KB:
[warpgroup][warp][lane][4 B]), and an exception block (32-B header: per-warp start offsets for the 16 consumer warps,
then up to 112 2-B entries). A scale byte 0x68..0x77 (64 <= sf < 256: ~98.7% of the random weights' blocks) is
0x68 + nibble; any other byte gets an entry (8-bit position in the warp's 256 B, 6-bit byte - 0x40). prepare()
checks the fit (every byte 0x50..0x7E, <= 112 entries per stage) and otherwise keeps the uncompressed copies.

Consumer: at each stage start a warp expands its lane's nibble word into the two scale words (5 ALU ops); a warp whose
slice has entries patches them through a 256-B scratch in the free tail of a ring slot (the TMA now fills only the
first 35,072 B of each 36,864-B slot). Everything after (decode, wgmma, slot release) is unchanged.
usage: python tools/patch_xcsc.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]
pre, post = full[:_a], full[_b:]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt or (cnt is None and n >= 1), (n, old[:160])
    src = src.replace(old, new)


def prep(old, new, cnt=1):
    global post
    n = post.count(old)
    assert n == cnt, (n, old[:160])
    post = post.replace(old, new)


rep("#define OKC_DEBUG 0\n", "#define OKC_DEBUG 0\n#ifndef OKC_CSC\n#define OKC_CSC 0\n#endif\n")
rep("constexpr int WGS_PIECE = 9216;",
    "constexpr int WGS_GB = OKC_CSC ? 35072 : 36864;  // a stage's bytes in global memory (CSC: compressed scales)\n"
    "constexpr int WGS_PIECE = 9216;")
rep("      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;\n"
    "      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" ::\"r\"(smem_u32(bar)), \"r\"(UNIT_BYTES) : \"memory\");\n",
    "      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_GB;\n"
    "      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" ::\"r\"(smem_u32(bar)), \"r\"(WGS_GB) : \"memory\");\n")
rep("\"r\"(smem_u32(ring + ws * UNIT_BYTES)), \"l\"(src), \"r\"(UNIT_BYTES)",
    "\"r\"(smem_u32(ring + ws * UNIT_BYTES)), \"l\"(src), \"r\"(WGS_GB)", None)
rep("  const unsigned char* pc0 = ring + wg * WGS_PIECE;\n",
    "  const unsigned char* pc0 = ring + wg * (OKC_CSC ? 8192 : WGS_PIECE);\n")
rep("    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);\n",
    "#if OKC_CSC\n"
    "    const uint2 scs = wgs_csc_scales(reinterpret_cast<const unsigned char*>(ring), ws, wg * 4 + wp, lane);\n"
    "#else\n"
    "    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);\n"
    "#endif\n")
rep("  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();\n",
    "#if OKC_CSC\n"
    "  TORCH_CHECK(w.size() > 15, \"OKC_CSC needs the compressed WGS copies (w[14], w[15])\");\n"
    "  p.wAs = (const unsigned char*)w[14].data_ptr(); p.wBs = (const unsigned char*)w[15].data_ptr();\n"
    "#else\n"
    "  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();\n"
    "#endif\n")
# CSCP (-DOKC_CSCP=1 with OKC_CSC): within a segment, a warp expands / patches the NEXT stage's scales at the end of
# the current one when that stage has already landed (lane 0's test, then every lane's own acquire), so the patch
# round trip overlaps the stage's last wgmma group instead of delaying the next stage's first one
rep("#ifndef OKC_CSC\n#define OKC_CSC 0\n#endif\n", "#ifndef OKC_CSC\n#define OKC_CSC 0\n#endif\n#ifndef OKC_CSCP\n#define OKC_CSCP 0\n#endif\n")
rep("  const unsigned char* pc0 = ring + wg * (OKC_CSC ? 8192 : WGS_PIECE);\n",
    "  const unsigned char* pc0 = ring + wg * (OKC_CSC ? 8192 : WGS_PIECE);\n"
    "#if OKC_CSC && OKC_CSCP\n"
    "  uint2 nscs = make_uint2(0u, 0u);  // the next stage's scale words, when expanded early\n"
    "  bool nok = false;\n"
    "  int rem = s1 - s0;                // stages of this segment not yet run\n"
    "#endif\n")
rep("""#if OKC_CSC
    const uint2 scs = wgs_csc_scales(reinterpret_cast<const unsigned char*>(ring), ws, wg * 4 + wp, lane);
#else
""", """#if OKC_CSC && OKC_CSCP
    const uint2 scs = nok ? nscs : wgs_csc_scales(reinterpret_cast<const unsigned char*>(ring), ws, wg * 4 + wp, lane);
    nok = false;
#elif OKC_CSC
    const uint2 scs = wgs_csc_scales(reinterpret_cast<const unsigned char*>(ring), ws, wg * 4 + wp, lane);
#else
""")
rep("""    prev = xs;
    ++seq;
  };
  stage(std::true_type{});""", """#if OKC_CSC && OKC_CSCP
    if (--rem > 0) {  // the segment's next stage: if it landed, expand its scales now (behind this stage's last group)
      const int wsn = (seq + 1) % WGS_NS;
      const uint32_t parn = (uint32_t)((seq + 1) / WGS_NS) & 1u;
      uint32_t done = 0;
      if (lane == 0)
        asm volatile("{\\n .reg .pred p;\\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"
                     : "=r"(done) : "r"(smem_u32(S.bars + BW_F + wsn)), "r"(parn) : "memory");
      done = __shfl_sync(0xffffffffu, done, 0);
      if (done) {
        mbar_wait(S.bars + BW_F + wsn, parn);  // (complete: every lane's own acquire)
        nscs = wgs_csc_scales(reinterpret_cast<const unsigned char*>(ring), wsn, wg * 4 + wp, lane);
        nok = true;
      }
    }
#endif
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});""")
helper = r"""#if OKC_CSC
// this lane's 8 scale bytes of the stage in ring slot ws (compressed: nibble word + the warp's exception entries);
// 32-bit shared addresses throughout (generic pointers cost registers at the 96-register cap: CSC + MS1 spilled)
__device__ __forceinline__ uint2 wgs_csc_scales(const unsigned char* ring, int ws, int w16, int lane) {
  const uint32_t rs = smem_u32(ring);
  const uint32_t cz = rs + (uint32_t)(ws * UNIT_BYTES + 32768);
  uint32_t nb, e0, e1;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(nb) : "r"(cz + (uint32_t)((w16 * 32 + lane) * 4)) : "memory");
  asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(e0) : "r"(cz + 2048u + (uint32_t)w16) : "memory");
  asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(e1) : "r"(cz + 2049u + (uint32_t)w16) : "memory");
  uint2 sv;
  sv.x = (nb & 0x0F0F0F0Fu) + 0x68686868u;
  sv.y = ((nb >> 4) & 0x0F0F0F0Fu) + 0x68686868u;
  if (e1 > e0) {  // bytes outside the nibble window (most stages): through a 256-B scratch in a ring slot's free tail
    const uint32_t scr = rs + (uint32_t)((w16 / 7) * UNIT_BYTES + WGS_GB + (w16 % 7) * 256);
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" ::"r"(scr + (uint32_t)lane * 8u), "r"(sv.x), "r"(sv.y) : "memory");
    __syncwarp();
    for (uint32_t i = e0 + (uint32_t)lane; i < e1; i += 32u) {
      uint32_t en;
      asm volatile("ld.shared.u16 %0, [%1];\n" : "=r"(en) : "r"(cz + 2048u + 32u + 2u * i) : "memory");
      asm volatile("st.shared.u8 [%0], %1;\n" ::"r"(scr + (en & 255u)), "r"(0x40u + (en >> 8)) : "memory");
    }
    __syncwarp();
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(sv.x), "=r"(sv.y) : "r"(scr + (uint32_t)lane * 8u) : "memory");
    __syncwarp();  // the scratch is rewritten at this warp's next stage
  }
  return sv;
}
#endif
"""
anchor = "constexpr int WGS_GB = OKC_CSC ? 35072 : 36864;"
i = src.index(anchor)
j = src.index("\n", src.index("constexpr int WGS_PIECE = 9216;", i)) + 1
src = src[:j] + helper + src[j:]

# ---- python: CSC copies of the WGS weights, used when they fit
prep("def _main_defines(sfx):\n",
     r'''XCSC = True  # WGS copies with losslessly compressed scales (tools/patch_xcsc.py) when the weights fit
XCSC_CAP = (256 - 32) // 2


def _wgs_csc(cw):
    """WGS copy (uint8, [stage][warpgroup][8 KB codes + 1 KB scales]) -> CSC layout [stage][35072 B], fits."""
    n = cw.numel() // 36864
    c = cw.view(n, 4, 9216)
    dev = c.device
    codes = c[:, :, :8192].reshape(n, 32768)
    sb = c[:, :, 8192:].reshape(n, 4, 4, 32, 2, 4).to(torch.int32)  # stage, warpgroup, warp, lane, word, byte
    inwin = (sb >= 0x68) & (sb <= 0x77)
    ok = bool(((sb >= 0x50) & (sb <= 0x7E)).all())
    v = torch.where(inwin, sb - 0x68, torch.zeros_like(sb))
    nib = (v[:, :, :, :, 0, :] | (v[:, :, :, :, 1, :] << 4)).to(torch.uint8).reshape(n, 2048)
    exc = ~inwin
    lane = torch.arange(32, device=dev).view(1, 1, 1, 32, 1, 1)
    word = torch.arange(2, device=dev).view(1, 1, 1, 1, 2, 1)
    byte = torch.arange(4, device=dev).view(1, 1, 1, 1, 1, 4)
    ent = (lane * 8 + word * 4 + byte) | ((sb - 0x40) << 8)
    cnt_w = exc.sum(dim=(3, 4, 5)).reshape(n, 16)
    tot = cnt_w.sum(dim=1)
    ok = ok and bool((tot <= XCSC_CAP).all())
    excb = torch.zeros((n, 256), dtype=torch.uint8, device=dev)
    starts = torch.zeros((n, 17), dtype=torch.int64, device=dev)
    starts[:, 1:] = torch.cumsum(cnt_w, dim=1)
    excb[:, :17] = starts.clamp(max=255).to(torch.uint8)
    e_all = ent[exc]  # stage, then warp order
    st_idx = torch.nonzero(exc, as_tuple=True)[0]
    first = torch.zeros(n + 1, dtype=torch.int64, device=dev)
    first[1:] = torch.cumsum(tot, 0)
    idx_in = torch.arange(e_all.numel(), device=dev) - first[st_idx]
    keep = idx_in < XCSC_CAP
    e16 = e_all[keep].to(torch.int32)
    off = 32 + 2 * idx_in[keep]
    excb[st_idx[keep], off] = (e16 & 0xFF).to(torch.uint8)
    excb[st_idx[keep], off + 1] = (e16 >> 8).to(torch.uint8)
    return torch.cat([codes, nib, excb], dim=1).contiguous().view(-1), ok


def _main_defines(sfx):
''')
prep('''    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
''', '''    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    if XCSC and prmt and _wgs_on():
        ca, oka = _wgs_csc(state["w"][12])
        cb, okb = _wgs_csc(state["w"][13])
        if oka and okb:  # w[14], w[15]: the compressed copies (CSC builds read them; w[12], w[13] stay for the rest)
            state["w"] += [ca, cb]
            state["sfx"] = state["sfx"] + ("-DOKC_CSC=1",)
''')
open(sys.argv[2], "w").write(pre + src + post)
print("patched ->", sys.argv[2])
