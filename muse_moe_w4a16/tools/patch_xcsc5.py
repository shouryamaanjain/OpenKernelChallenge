"""Patch a consumer-side OKC_CSC external WGS kernel (tools/patch_xcsc.py output) with OKC_CSC5: 5-bit block scales,
so the consumers almost never patch. A stage = codes (32 KB) | the lanes' nibble words (2 KB, as CSC) | one byte of
5th bits per lane (512 B: bit i -> scale byte i of the lane's first scale word, bit 4 + i -> of its second) | a 64-B
exception block (per-warp start offsets, then up to 16 2-B entries) = 35,392 B (-3.99% vs -4.86% for CSC). The 5-bit
window covers e4m3 exponents 5..8 (32 <= sf <= 448): only scales below 32 (~3e-7 of the random weights' blocks, about
one per expert matrix) are exceptions, so the per-warp patch round trip (3 syncwarps, a scratch store and reload in
~96% of CSC's warp-stages) leaves the common path: the decode is 2 loads + ~10 ALU ops (the 5th bits spread by one
multiply). Copies at w[16], w[17]; the launcher reads them with OKC_CSC5.
usage: python tools/patch_xcsc5.py in.py out.py"""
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


rep("#ifndef OKC_CSC\n#define OKC_CSC 0\n#endif\n",
    "#ifndef OKC_CSC\n#define OKC_CSC 0\n#endif\n#ifndef OKC_CSC5\n#define OKC_CSC5 0\n#endif\n"
    "#if OKC_CSC5 && !OKC_CSC\n#error \"OKC_CSC5 needs OKC_CSC\"\n#endif\n")
rep("constexpr int WGS_GB = OKC_CSC ? 35072 : 36864;",
    "constexpr int WGS_GB = OKC_CSC5 ? 35392 : OKC_CSC ? 35072 : 36864;")
rep("#if OKC_CSC\n"
    "  TORCH_CHECK(w.size() > 15, \"OKC_CSC needs the compressed WGS copies (w[14], w[15])\");\n"
    "  p.wAs = (const unsigned char*)w[14].data_ptr(); p.wBs = (const unsigned char*)w[15].data_ptr();\n",
    "#if OKC_CSC5\n"
    "  TORCH_CHECK(w.size() > 17, \"OKC_CSC5 needs the 5-bit WGS copies (w[16], w[17])\");\n"
    "  p.wAs = (const unsigned char*)w[16].data_ptr(); p.wBs = (const unsigned char*)w[17].data_ptr();\n"
    "#elif OKC_CSC\n"
    "  TORCH_CHECK(w.size() > 15, \"OKC_CSC needs the compressed WGS copies (w[14], w[15])\");\n"
    "  p.wAs = (const unsigned char*)w[14].data_ptr(); p.wBs = (const unsigned char*)w[15].data_ptr();\n")
rep("#elif OKC_CSC\n    const uint2 scs = wgs_csc_scales(reinterpret_cast<const unsigned char*>(ring), ws, wg * 4 + wp, lane);\n",
    "#elif OKC_CSC5\n    const uint2 scs = wgs_csc5_scales(reinterpret_cast<const unsigned char*>(ring), ws, wg * 4 + wp, lane);\n"
    "#elif OKC_CSC\n    const uint2 scs = wgs_csc_scales(reinterpret_cast<const unsigned char*>(ring), ws, wg * 4 + wp, lane);\n")
helper = r"""#if OKC_CSC5
// this lane's 8 scale bytes (5-bit: nibble word + one byte of 5th bits); exceptions (sf < 32) patched in registers
__device__ __forceinline__ uint2 wgs_csc5_scales(const unsigned char* ring, int ws, int w16, int lane) {
  const uint32_t rs = smem_u32(ring);
  const uint32_t cz = rs + (uint32_t)(ws * UNIT_BYTES + 32768);
  uint32_t nb, xb, e0, e1;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(nb) : "r"(cz + (uint32_t)((w16 * 32 + lane) * 4)) : "memory");
  asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(xb) : "r"(cz + 2048u + (uint32_t)(w16 * 32 + lane)) : "memory");
  asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(e0) : "r"(cz + 2560u + (uint32_t)w16) : "memory");
  asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(e1) : "r"(cz + 2561u + (uint32_t)w16) : "memory");
  // 5th bits to bit 4 of each byte: four disjoint shifted copies of the 4-bit field (no carries), masked
  const uint32_t xl = ((xb & 15u) * 0x02040810u) & 0x10101010u;
  const uint32_t xh = ((xb >> 4) * 0x02040810u) & 0x10101010u;
  uint2 sv;
  sv.x = (nb & 0x0F0F0F0Fu) | xl | 0x60606060u;          // e4m3 byte = 0x60 + 5-bit code (exponents 5..8)
  sv.y = ((nb >> 4) & 0x0F0F0F0Fu) | xh | 0x60606060u;
  for (uint32_t i = e0; i < e1; ++i) {  // a scale below 32 in this warp's slice (rare): patched in registers
    uint32_t en;  // (every lane reads the same entry; its owner lane inserts the byte; no scratch)
    asm volatile("ld.shared.u16 %0, [%1];\n" : "=r"(en) : "r"(cz + 2560u + 32u + 2u * i) : "memory");
    const uint32_t pos = en & 255u, val = 0x40u + (en >> 8), sh = (pos & 3u) * 8u;
    if ((pos >> 3) == (uint32_t)lane) {
      if (pos & 4u) sv.y = (sv.y & ~(0xFFu << sh)) | (val << sh);
      else sv.x = (sv.x & ~(0xFFu << sh)) | (val << sh);
    }
  }
  return sv;
}
#endif
"""
anchor = "#if OKC_CSC\n// this lane's 8 scale bytes of the stage in ring slot ws"
assert src.count(anchor) == 1
src = src.replace(anchor, helper + anchor)
# python: the 5-bit copies (appended as w[16], w[17] when they fit)
prep("def _main_defines(sfx):\n", r'''XCSC5_CAP = (64 - 32) // 2


def _wgs_csc5(cw):
    """WGS copy -> 5-bit layout [stage][35392 B] (codes | nibble words | 5th-bit bytes | 64-B exceptions), fits."""
    n = cw.numel() // 36864
    c = cw.view(n, 4, 9216)
    dev = c.device
    codes = c[:, :, :8192].reshape(n, 32768)
    sb = c[:, :, 8192:].reshape(n, 4, 4, 32, 2, 4).to(torch.int32)  # stage, warpgroup, warp, lane, word, byte
    inwin = (sb >= 0x60) & (sb <= 0x7E)
    ok = bool(((sb >= 0x50) & (sb <= 0x7E)).all())
    v = torch.where(inwin, sb - 0x60, torch.zeros_like(sb))
    nib = ((v[:, :, :, :, 0, :] & 15) | ((v[:, :, :, :, 1, :] & 15) << 4)).to(torch.uint8).reshape(n, 2048)
    xbit = (v >> 4) & 1                                               # stage, q, warp, lane, word, byte
    sh = (torch.arange(2, device=dev).view(1, 1, 1, 1, 2, 1) * 4 + torch.arange(4, device=dev).view(1, 1, 1, 1, 1, 4))
    xby = (xbit << sh).sum(dim=(4, 5)).to(torch.uint8).reshape(n, 512)
    exc = ~inwin
    lane = torch.arange(32, device=dev).view(1, 1, 1, 32, 1, 1)
    word = torch.arange(2, device=dev).view(1, 1, 1, 1, 2, 1)
    byte = torch.arange(4, device=dev).view(1, 1, 1, 1, 1, 4)
    ent = (lane * 8 + word * 4 + byte) | ((sb - 0x40) << 8)
    cnt_w = exc.sum(dim=(3, 4, 5)).reshape(n, 16)
    tot = cnt_w.sum(dim=1)
    ok = ok and bool((tot <= XCSC5_CAP).all())
    excb = torch.zeros((n, 64), dtype=torch.uint8, device=dev)
    starts = torch.zeros((n, 17), dtype=torch.int64, device=dev)
    starts[:, 1:] = torch.cumsum(cnt_w, dim=1)
    excb[:, :17] = starts.clamp(max=255).to(torch.uint8)
    e_all = ent[exc]
    st_idx = torch.nonzero(exc, as_tuple=True)[0]
    first = torch.zeros(n + 1, dtype=torch.int64, device=dev)
    first[1:] = torch.cumsum(tot, 0)
    idx_in = torch.arange(e_all.numel(), device=dev) - first[st_idx]
    keep = idx_in < XCSC5_CAP
    e16 = e_all[keep].to(torch.int32)
    off = 32 + 2 * idx_in[keep]
    excb[st_idx[keep], off] = (e16 & 0xFF).to(torch.uint8)
    excb[st_idx[keep], off + 1] = (e16 >> 8).to(torch.uint8)
    return torch.cat([codes, nib, xby, excb], dim=1).contiguous().view(-1), ok


def _main_defines(sfx):
''')
prep('''        if oka and okb:  # w[14], w[15]: the compressed copies (CSC builds read them; w[12], w[13] stay for the rest)
            state["w"] += [ca, cb]
''', '''        if oka and okb:  # w[14], w[15]: the compressed copies (CSC builds read them; w[12], w[13] stay for the rest)
            state["w"] += [ca, cb]
            c5a, ok5a = _wgs_csc5(state["w"][12])
            c5b, ok5b = _wgs_csc5(state["w"][13])
            if ok5a and ok5b:  # w[16], w[17]: the 5-bit copies (OKC_CSC5 builds)
                state["w"] += [c5a, c5b]
''')
open(sys.argv[2], "w").write(pre + src + post)
print("patched ->", sys.argv[2])
