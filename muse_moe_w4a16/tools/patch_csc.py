"""Patch our kernel (sub_v150par lineage) with CSC: losslessly compressed block scales in the A-only builds (bs <= 32).

An A stage in global memory becomes 34,304 B + 256 B of exceptions = 35,072 B instead of 36,864 (-4.9% of every A
unit's DRAM bytes): the 32 granules' codes (32 KB, contiguous, unchanged), then each lane's 16 scale bytes as 16
nibbles (2 KB: [warp][lane][2 words]), then an exception block (16-B header: per-warp start offsets, then 2-B entries).
A scale byte (E5M3 of sf * 2^7) with exponent field 28 or 29 (64 <= sf < 256: ~98.7% of the random weights' blocks)
is 0xE0 | nibble; any other byte keeps its mantissa in the nibble and gets an entry (9-bit position in the warp's 512 B,
6-bit byte - 0xC0). prepare() checks that every byte fits (0xC8..0xF7) and every stage has <= 120 entries, and
otherwise compiles the uncompressed builds.

Consumer: per A unit, a warp loads its lane's 2 nibble words, expands them to the 4 scale words (6 ALU ops), and if
its slice has entries, writes the words to a per-warp 512-B scratch, patches the bytes, and reads them back. The A
loop then takes the scale words from registers; codes come from the contiguous granules. W units are untouched (CSC
is only allowed with DBG_NOW, the A-only builds).
usage: python tools/patch_csc.py in.py out.py"""
import re
import sys

full = open(sys.argv[1]).read()
_a = full.index('\nCUDA_SRC = r"""') + 1 if '\nCUDA_SRC = r"""' in full else full.index("\nCUDA_SRC = r'''") + 1
_q = full[_a + len("CUDA_SRC = r"):_a + len("CUDA_SRC = r") + 3]
_b = full.index("\n" + _q, _a + 20) + 1
src = full[_a:_b]
py = full[:_a], full[_b:]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:200])
    src = src.replace(old, new)


rep("constexpr int STAGE = 32 * GRAN;             // A unit: one m-tile x full K (36 KB)\n",
    "constexpr int STAGE = 32 * GRAN;             // A unit: one m-tile x full K (36 KB)\n"
    "#ifdef CSC\n"
    "#ifndef DBG_NOW\n#error \"CSC: A-only builds\"\n#endif\n"
    "#ifdef NCW16\n#error \"CSC: 8 consumer warps x 4 granules\"\n#endif\n"
    "constexpr int CSC_EXC = 256;                 // exception block: 16-B header (per-warp start offsets) + 120 entries\n"
    "constexpr int ASTG = 32768 + 2048 + CSC_EXC;  // CSC: an A unit's bytes in global memory (codes, nibbles, exceptions)\n"
    "#else\n"
    "constexpr int ASTG = STAGE;\n"
    "#endif\n")
# global strides and byte counts of A stages
n_tx = len(re.findall(r"mbar_expect_tx\(([^;]*), STAGE\);", src))
assert n_tx == 10, n_tx
src = re.sub(r"mbar_expect_tx\(([^;]*), STAGE\);", r"mbar_expect_tx(\1, ASTG);", src)
rep("* STAGE, STAGE,", "* ASTG, ASTG,", 9)
rep("    const uint8_t* base = (ph == 0 ? p.w1 : p.w2) + (size_t)(d.mt % 32) * STAGE;\n",
    "    const uint8_t* base = (ph == 0 ? p.w1 : p.w2) + (size_t)(d.mt % 32) * ASTG;\n")
rep("    const uint8_t* base = ph == 0 ? p.w1 + ((size_t)d.e * NMT1 + d.mt) * STAGE : p.w2 + ((size_t)d.e * NMT2 + d.mt) * STAGE;\n",
    "    const uint8_t* base = ph == 0 ? p.w1 + ((size_t)d.e * NMT1 + d.mt) * ASTG : p.w2 + ((size_t)d.e * NMT2 + d.mt) * ASTG;\n")
rep("        tma_load_ef(dst, base, STAGE, full, S.nche[d.e] > 1 ? l2_evict_normal() : pol);\n",
    "        tma_load_ef(dst, base, ASTG, full, S.nche[d.e] > 1 ? l2_evict_normal() : pol);\n")
rep("        tma_load_ef(dst, base, STAGE, full, pol);\n", "        tma_load_ef(dst, base, ASTG, full, pol);\n")
rep("    const size_t n1 = (size_t)NEXP * NMT1 * STAGE, n2 = (size_t)NEXP * NMT2 * STAGE;\n",
    "    const size_t n1 = (size_t)NEXP * NMT1 * ASTG, n2 = (size_t)NEXP * NMT2 * ASTG;\n")
# per-warp scale scratch (CSC)
rep("constexpr int BAR_OFF = BST_OFF + BST_BYTES;\n",
    "#ifdef CSC\n"
    "constexpr int CSC_OFF = BST_OFF + BST_BYTES;   // per consumer warp 512 B: its lanes' scale words while patched\n"
    "constexpr int CSC_BYTES = NCW * 512;\n"
    "#else\n"
    "constexpr int CSC_OFF = BST_OFF + BST_BYTES;\n"
    "constexpr int CSC_BYTES = 0;\n"
    "#endif\n"
    "constexpr int BAR_OFF = CSC_OFF + CSC_BYTES;\n")
# the A loop with the scale words in registers and contiguous codes
old_sm = src[src.index("template <bool PROBE = false>\n__device__ __forceinline__ void stage_mma("):src.index("#ifdef AEARLY\n// AEARLY: the warp's whole slice")]
new_sm = old_sm
new_sm = new_sm.replace("template <bool PROBE = false>\n__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],\n"
                        "                                          float (&acc)[4], uint32_t pb0 = 0, uint32_t pp0 = 0, uint32_t pb1 = 0,\n"
                        "                                          uint32_t pp1 = 0, uint32_t* pok = nullptr) {\n",
                        "#ifdef CSC\n// CSC: codes contiguous per granule (1 KB), this lane's scale word of granule G = sel4(csv, G)\n"
                        "__device__ __forceinline__ void stage_mma_c(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],\n"
                        "                                            float (&acc)[4], const uint4 csv) {\n")
assert new_sm != old_sm
new_sm = new_sm.replace("  const unsigned char* piece = st_smem + warp * GPW * GRAN;\n", "  const unsigned char* piece = st_smem + warp * GPW * 1024;\n")
new_sm = new_sm.replace("    const unsigned char* gr = piece + G * GRAN;\n    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);\n",
                        "    const unsigned char* gr = piece + G * 1024;\n    const uint32_t sw = sel4(csv, G);\n")
new_sm = re.sub(r"#ifdef APROBE\n      if constexpr \(PROBE\) \{\n.*?\n      \}\n#endif\n", "", new_sm, flags=re.S)
assert "PROBE" not in new_sm and "GRAN" not in new_sm, new_sm
new_sm += "#endif\n\n"
# this warp's scale words of the slot's A unit, exceptions patched
new_sm += r"""#ifdef CSC
__device__ __forceinline__ uint4 csc_scales(const unsigned char* st_smem, unsigned char* scr, int warp, int lane) {
  const unsigned char* cz = st_smem + 32768;
  const uint2 nb = *reinterpret_cast<const uint2*>(cz + (warp * 32 + lane) * 8);
  uint4 sv;
  sv.x = (nb.x & 0x0F0F0F0Fu) | 0xE0E0E0E0u;
  sv.y = ((nb.x >> 4) & 0x0F0F0F0Fu) | 0xE0E0E0E0u;
  sv.z = (nb.y & 0x0F0F0F0Fu) | 0xE0E0E0E0u;
  sv.w = ((nb.y >> 4) & 0x0F0F0F0Fu) | 0xE0E0E0E0u;
  const int e0 = cz[2048 + warp], e1 = cz[2049 + warp];
  if (e1 > e0) {  // (almost every unit) bytes outside the nibble window: through the warp's scratch
    *reinterpret_cast<uint4*>(scr + lane * 16) = sv;
    __syncwarp();
    const unsigned short* ent = reinterpret_cast<const unsigned short*>(cz + 2048 + 16);
    for (int i = e0 + lane; i < e1; i += 32) {
      const uint32_t en = ent[i];
      scr[en & 511u] = (unsigned char)(0xC0u + (en >> 9));
    }
    __syncwarp();
    sv = *reinterpret_cast<const uint4*>(scr + lane * 16);
    __syncwarp();  // the scratch is rewritten by this warp's next unit
  }
  return sv;
}
#endif

"""
src = src.replace(old_sm, old_sm + new_sm)
rep("#else\n        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);\n#endif\n",
    "#elif defined(CSC)\n        stage_mma_c(ring + slot * STAGE, warp, lane, bq, acc,\n"
    "                    csc_scales(ring + slot * STAGE, const_cast<unsigned char*>(ring) - RING_OFF + CSC_OFF + warp * 512, warp, lane));\n"
    "#else\n        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);\n#endif\n")
pre, post = py


def prep(old, new, cnt=1):
    global post
    n = post.count(old)
    assert n == cnt, (n, old[:200])
    post = post.replace(old, new)


prep("def _bucket_flags(b):\n",
     "CSC = True  # A-only builds read losslessly compressed scales (tools/patch_csc.py) when the weights fit\n"
     "_CSC_ON = False\n\n\n"
     "def _bucket_flags(b):\n")
prep('    return ["-DDBG_NOW", "-DEARLYARR"] + x if b == 8 else ["-DDBG_NOW", "-DMPASS", "-DEARLYARR"] + x if b else ["-DWCE"]\n',
     '    c = ["-DCSC"] if _CSC_ON else []\n'
     '    return ["-DDBG_NOW", "-DEARLYARR"] + x + c if b == 8 else ["-DDBG_NOW", "-DMPASS", "-DEARLYARR"] + x + c if b else ["-DWCE"]\n')
prep('(f"_b{b}" if b else "")', '(f"_b{b}" if b else "") + ("_csc" if b and _CSC_ON else "")')
prep("def prepare(weights: Weights):\n",
     r"""CSC_EXC = 256
CSC_CAP = (CSC_EXC - 16) // 2


def _csc_pack(wr):
    # old A-stage layout uint8 [n_mt, 32, 1152] -> CSC layout uint8 [n_mt, 34816 + CSC_EXC], fits
    n_mt = wr.shape[0]
    dev = wr.device
    codes = wr[:, :, :1024].reshape(n_mt, 32768)
    sb = wr[:, :, 1024:].reshape(n_mt, 8, 4, 32, 4).to(torch.int32)  # [m-tile, warp, granule of the warp, lane, byte]
    inwin = (sb >= 0xE0) & (sb <= 0xEF)
    exc = ~inwin
    ok = bool(((sb >= 0xC8) & (sb <= 0xF7)).all())
    v = torch.where(inwin, sb - 0xE0, sb & 7)
    wa = v[:, :, 0] | (v[:, :, 1] << 4)  # word 0: byte k = granule 0's byte k | granule 1's byte k << 4
    wb = v[:, :, 2] | (v[:, :, 3] << 4)
    nib = torch.stack([wa, wb], dim=3).to(torch.uint8).reshape(n_mt, 2048)  # [warp][lane][word][byte]
    lane = torch.arange(32, device=dev).view(1, 1, 1, 32, 1)
    g = torch.arange(4, device=dev).view(1, 1, 4, 1, 1)
    k = torch.arange(4, device=dev).view(1, 1, 1, 1, 4)
    ent = (lane * 16 + g * 4 + k) | ((sb - 0xC0) << 9)
    cnt_w = exc.sum(dim=(2, 3, 4))
    tot = cnt_w.sum(dim=1)
    ok = ok and bool((tot <= CSC_CAP).all())
    excb = torch.zeros((n_mt, CSC_EXC), dtype=torch.uint8, device=dev)
    starts = torch.zeros((n_mt, 9), dtype=torch.int64, device=dev)
    starts[:, 1:] = torch.cumsum(cnt_w, dim=1)
    excb[:, :9] = starts.clamp(max=255).to(torch.uint8)
    e_all = ent[exc]  # m-tile, then warp order
    mt_idx = torch.nonzero(exc, as_tuple=True)[0]
    first = torch.zeros(n_mt + 1, dtype=torch.int64, device=dev)
    first[1:] = torch.cumsum(tot, 0)
    idx_in = torch.arange(e_all.numel(), device=dev) - first[mt_idx]
    keep = idx_in < CSC_CAP
    e16 = e_all[keep].to(torch.int32)
    off = 16 + 2 * idx_in[keep]
    excb[mt_idx[keep], off] = (e16 & 0xFF).to(torch.uint8)
    excb[mt_idx[keep], off + 1] = (e16 >> 8).to(torch.uint8)
    return torch.cat([codes, nib, excb], dim=1).contiguous(), ok


def prepare(weights: Weights):
    global _CSC_ON
""")
prep("""    for e in range(LOCAL):
        w1[e] = _repack(weights["w13"][e], weights["w13_sf"][e], rows13)
        w2[e] = _repack(weights["w2"][e], weights["w2_sf"][e], rows2)
""", """    for e in range(LOCAL):
        w1[e] = _repack(weights["w13"][e], weights["w13_sf"][e], rows13)
        w2[e] = _repack(weights["w2"][e], weights["w2_sf"][e], rows2)
    csc_ok = CSC
    if CSC:
        w1c = torch.empty((LOCAL, 512, 34816 + CSC_EXC), dtype=torch.uint8, device=device)
        w2c = torch.empty((LOCAL, 256, 34816 + CSC_EXC), dtype=torch.uint8, device=device)
        for e in range(LOCAL):
            w1c[e], ok1 = _csc_pack(w1[e])
            w2c[e], ok2 = _csc_pack(w2[e])
            csc_ok = csc_ok and ok1 and ok2
    _CSC_ON = csc_ok
""")
prep("""        "grid": torch.cuda.get_device_properties(device).multi_processor_count,
    }
""", """        "grid": torch.cuda.get_device_properties(device).multi_processor_count,
    }
    if csc_ok:
        state["w1c"], state["w2c"] = w1c, w2c
""")
prep("""    _module(M).moe_forward(x, data["topk_ids"].contiguous(), data["topk_weights"].contiguous(), cfg["local_start"],
                          state["w1"], state["w2"],""",
     """    csc = _CSC_ON and M <= 32
    _module(M).moe_forward(x, data["topk_ids"].contiguous(), data["topk_weights"].contiguous(), cfg["local_start"],
                          state["w1c" if csc else "w1"], state["w2c" if csc else "w2"],""")
open(sys.argv[2], "w").write(pre + src + post)
print("patched ->", sys.argv[2])
