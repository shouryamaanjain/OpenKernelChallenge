"""Patch a hybrid submission's external WGS kernel with OKC_WGSDX (off unless -DOKC_WGSDX=1, or default 1 with the
third argument): phase A reads x straight from the input rows instead of the start-up gather.

Why: the W path's first consumer stage is ~10-11.5 us after launch (H200 bs256; local bs32 ~10 us) because phase A's x
tiles come from xA, a packed copy every CTA gathers at the start (cold x loads -> permuted stores -> CTA sync ->
red.release.gpu on xready -> the x producer's acquire poll -> TMA behind the weight ring). The packing exists only
because of KPERM3 (pair-granular K permutation inside each 256-K stage, so a lane's scales are 8 bytes per stage).

With WGSDX the phase-A weight copy is in natural K order (scales [warp][load group][g][j][h]: 8 bytes per lane per
load group, one LDS.64 per load group instead of per stage), and the x producer warp issues, per stage, one 2-D
tensor-map TMA per (token row, 64-K block) of x (box 64 x 1, 128 B swizzle) into the x slot laid out as the fat path's
[kb 4][n8 group][8 rows][128 B] (wg_desc_sw128, k-step j of block kb at +32 j; MS1 ldmatrix rows at chunk (2 j + half)
^ row). No gather, no xready: the consumers reach the start-up join right after routing, the weight producer waits for
the x producer's first stage (named barrier 12: x first in the SM's response queue). Padding rows of a slot are not
written (stale): they only feed output columns >= the job's token count, which no epilogue stores, and the stream-K
finisher zeroes whole n-tiles of its fixup slot.
usage: python tools/patch_wgsdx.py in.py out.py [default]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 0
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]
py = [full[:_a], full[_b:]]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


def prep(i, old, new, cnt=1):
    n = py[i].count(old)
    assert n == cnt, (i, n, old[:160])
    py[i] = py[i].replace(old, new)


# ---------------------------------------------------------------------------------------------------- knobs, headers
rep("#include <cuda_runtime.h>\n#include <stdint.h>\n#ifndef OKC_DEBUG\n",
    "#include <cuda_runtime.h>\n#include <stdint.h>\n#include <cuda.h>\n#include <cudaTypedefs.h>\n"
    "#ifndef OKC_WGSDX\n#define OKC_WGSDX %d  // WGS phase A: x rows straight from x (tensor-map TMA), natural K, no gather\n#endif\n"
    "#ifndef OKC_WGSDXNF\n#define OKC_WGSDXNF 0  // (timing only, racy) WGSDX 2 without the consumers' proxy fence\n#endif\n"
    "#ifndef OKC_WGSDXF\n#define OKC_WGSDXF 1  // WGSDX: the weight producer waits for the x producer's first stage\n#endif\n"
    "#ifndef OKC_DEBUG\n" % dflt)
# ---------------------------------------------------------------------------------------------------- x producer
rep("__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {",
    "__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring, const CUtensorMap* tmx) {")
rep("""  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {""", """  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#if OKC_WGSDX
  {  // phase A: each stage's x slice straight from x, one TMA per (token row, 64-K block); the whole warp issues
    const int lane = threadIdx.x & 31;
    if (lane == 0 && (smem_u32(xring) & 1023u)) __trap();  // 128 B swizzle atoms must sit on 1 KB boundaries
    const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1);
    int curj = -1, cnt = 0, jb = 0, tokA = 0, tokB = 0;
    bool first = true;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15, j = u >> 5;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j; cnt = S.jC[j]; jb = S.jS[j];
        tokA = lane < cnt ? (S.ent[jb + lane] >> 3) : 0;
        tokB = lane + 32 < cnt ? (S.ent[jb + lane + 32] >> 3) : 0;
      }
      const uint32_t bar = smem_u32(S.bars + BX_F + xs), slot = smem_u32(xring + xs * WGS_XS);
#if OKC_WGSDX == 2
      // cp.async (LSU, not the TMA unit): row r's 512 B = one warp instruction, lane = 16-B chunk c (kb = c >> 3,
      // swizzled chunk (c & 7) ^ (r & 7)); the barrier completes when every lane's copies landed and lane 0 arrived
      // (token rows of the job cached per lane at the job change: rows lane / lane + 32, broadcast by shuffle; 8 rows
      // per batch, independent)
      const __nv_bfloat16* xl = p.x + st * 256 + lane * 8;
      const uint32_t dl = slot + (uint32_t)((lane >> 3) * 8192);
#pragma unroll 1
      for (int r0 = 0; r0 < cnt; r0 += 8) {
        const int tk = r0 < 32 ? tokA : tokB;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int r = r0 + k;
          const int tok = __shfl_sync(0xffffffffu, tk, r & 31);
          if (r < cnt) {
            const uint32_t dst = dl + (uint32_t)((r >> 3) * 1024 + k * 128 + (((lane & 7) ^ k) << 4));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" ::"r"(dst), "l"(xl + (size_t)tok * HD) : "memory");
          }
        }
      }
      asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\\n" ::"r"(bar) : "memory");
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(bar) : "memory");
#else
      if (lane == 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(bar), "r"((uint32_t)cnt * 512u) : "memory");
      __syncwarp();
      for (int q = lane; q < cnt * 4; q += 32) {
        const int r = q >> 2, kb = q & 3;
        const int tok = S.ent[jb + r] >> 3;
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n"
                     ::"r"(slot + (uint32_t)((kb * 8 + (r >> 3)) * 1024 + (r & 7) * 128)), "l"(tmx), "r"(st * 256 + kb * 64),
                     "r"(tok), "r"(bar) : "memory");
      }
#endif
      if (OKC_WGSDXF && first) { __syncwarp(); asm volatile("bar.arrive 12, 64;\\n" ::: "memory"); first = false; }
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
    if (OKC_WGSDXF && first) asm volatile("bar.arrive 12, 64;\\n" ::: "memory");  // (no phase-A stages here)
  }
  if ((threadIdx.x & 31) != 0) return;
#pragma unroll 1
  for (int pb = 1; pb < 2; ++pb) {
#else
  if ((threadIdx.x & 31) != 0) return;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
#endif""")
# ---------------------------------------------------------------------------------------------------- weight producer
rep("""#else
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_EARLYW
  asm volatile("bar.sync 10, 64;\\n" ::: "memory");  // this CTA's stage ranges (the x producer; the gather may still run)
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
#endif""", """#else
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_EARLYW
  asm volatile("bar.sync 10, 64;\\n" ::: "memory");  // this CTA's stage ranges (the x producer; the gather may still run)
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#if OKC_WGSDX && OKC_WGSDXF
  asm volatile("bar.sync 12, 64;\\n" ::: "memory");  // WGSDX: the x producer issued its first stage (x lands first)
#endif
  if ((threadIdx.x & 31) != 0) return;
#endif""")
# ---------------------------------------------------------------------------------------------------- consumers (wgs_seg)
rep("  const uint32_t ms1_off = (uint32_t)((((tid & 31) >> 3) & 1) * 128 + (tid & 7) * 16);",
    "  const uint32_t ms1_off = (uint32_t)((((tid & 31) >> 3) & 1) * 128 + (tid & 7) * 16);\n"
    "  // WGSDX phase A: ldmatrix row (tid & 7) of the 128 B swizzled atom, chunk (2 j + half) ^ row = 2 j ^ dx_hr\n"
    "  const uint32_t dx_r = (uint32_t)(tid & 7), dx_hr = (uint32_t)((((tid & 31) >> 3) & 1) ^ (tid & 7));")
rep("""    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);""",
    """    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
    if constexpr (OKC_WGSDX == 2 && !PB && !(OKC_MS1 && NTT == 1) && !OKC_WGSDXNF)
      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // WGSDX 2: cp.async (generic) -> wgmma reads""")
rep("  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);",
    "  const uint64_t xd0 = (OKC_WGSDX && !PB) ? wg_desc_sw128(xring_s) : wg_desc(xring_s, 128, 4096);")
rep("      const uint2 scg = scs;",
    "      // WGSDX phase A (natural K): load group lg's scales, [warp][lg][g][j][h], shared by the lane's quad\n"
    "      const uint2 scg = (OKC_WGSDX && !PB) ? *reinterpret_cast<const uint2*>(pc + 8192 + ((wp * 4 + lg) * 8 + g) * 8) : scs;")
rep("            ldsm_x2(xring_s + (uint32_t)(xs * WGS_XS) + (uint32_t)((lg * 4 + h * GS + jj) * 256) + ms1_off, b0, b1);",
    "            if (OKC_WGSDX && !PB)\n"
    "              ldsm_x2(xring_s + (uint32_t)(xs * WGS_XS) + (uint32_t)(lg * 8192) + dx_r * 128u +\n"
    "                      (((uint32_t)((h * GS + jj) * 2) ^ dx_hr) << 4), b0, b1);\n"
    "            else\n"
    "            ldsm_x2(xring_s + (uint32_t)(xs * WGS_XS) + (uint32_t)((lg * 4 + h * GS + jj) * 256) + ms1_off, b0, b1);")
rep("                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));",
    "                             xd + ((OKC_WGSDX && !PB) ? (uint64_t)(lg * 512 + (h * GS + jj) * 2)\n"
    "                                                      : (uint64_t)((lg * 4 + h * GS + jj) * 16)));")
# ---------------------------------------------------------------------------------------------------- kernel entry
rep("__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {\n  Smem& S = *reinterpret_cast<Smem*>(smem_raw);\n"
    "  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);",
    "__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p, const __grid_constant__ CUtensorMap tmx) {\n"
    "  Smem& S = *reinterpret_cast<Smem*>(smem_raw);\n"
    "  // (WGSDX: the x ring's 128 B swizzle atoms need 1 KB alignment: the rings start on a 1 KB boundary)\n"
    "  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + (OKC_WGSDX ? 1023 : 127)) / (OKC_WGSDX ? 1024 : 128)) * (OKC_WGSDX ? 1024 : 128));")
rep("    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));",
    "    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf), &tmx);")
rep("  wgs_gather(p, S);\n  DBG(7);", "#if !OKC_WGSDX\n  wgs_gather(p, S);\n#endif\n  DBG(7);")
# ---------------------------------------------------------------------------------------------------- host launcher
rep("  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;",
    "  size_t base = OKC_WGSDX ? ((sizeof(okc::Smem) + 1023) / 1024) * 1024 : ((sizeof(okc::Smem) + 127) / 128) * 128;")
rep("""#else
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#endif""", """#else
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#endif
#if OKC_WGSDX
  static_assert(!OKC_CSC, "WGSDX: natural-K phase-A copy has no CSC variant");
  TORCH_CHECK(w.size() > 14, "OKC_WGSDX needs the natural-K phase-A WGS copy (w[14])");
  p.wAs = (const unsigned char*)w[14].data_ptr();
#endif""")
rep("""  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;""",
    """  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
#if OKC_WGSDX
  {  // x [M, HD] bf16: boxes of 64 columns x 1 row, 128 B swizzle (phase A's x slices, one TMA per row and 64-K block)
    static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
    if (!enc) {
      cudaDriverEntryPointQueryResult q;
      cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
    }
    TORCH_CHECK(enc != nullptr, "cuTensorMapEncodeTiled unavailable");
    TORCH_CHECK(x.stride(1) == 1 && ((uintptr_t)x.data_ptr() & 15) == 0, "WGSDX: x rows must be contiguous, 16 B aligned");
    cuuint64_t dims[2] = {(cuuint64_t)okc::HD, (cuuint64_t)x.size(0)};
    cuuint64_t strides[1] = {(cuuint64_t)x.stride(0) * 2};
    cuuint32_t box[2] = {64, 1};
    cuuint32_t es[2] = {1, 1};
    CUresult r = enc(&tmx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (x) failed ", (int)r);
  }
#endif""")
rep("    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);\n"
    "    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);",
    "    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p, tmx);\n"
    "    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p, tmx);")
rep("  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);\n"
    "  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);",
    "  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p, tmx);\n"
    "  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p, tmx);")
# ---------------------------------------------------------------------------------------------------- Python: packing
prep(1, "_X_XCSC = False  # WGS copies", '''def _X__wgs_copy_dx(codes, sf, rows):
    """WGSDX phase-A copy: like _wgs_copy but in natural K order (no KPERM3) and scales [grp][warp][g][j][h] per stage
    and warpgroup (lane (g, t) of load group grp reads the 8 bytes of rows g / g + 8, k16 blocks 16 st + 4 grp + j)."""
    wn = _X__pack_codes_nat(codes, rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)                                    # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)                    # [R, 256]: one byte per row per 16 K
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             # ub, q, warp, h, g, st, grp, j (block 16 st + 4 grp + j)
    s = s.permute(0, 5, 1, 2, 6, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)  # ub, st, q, warp, grp, g, j, h
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


_X_WGSDX_COPY = True  # w[14]: the natural-K phase-A WGS copy (WGSDX builds read it; the others ignore it)


_X_XCSC = False  # WGS copies''')
prep(1, """        state["w"].append(torch.cat([_X__wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))
""", """        state["w"].append(torch.cat([_X__wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))
        if _X_WGSDX_COPY:
            assert not _X_XCSC, "WGSDX copy and CSC copies both want w[14]"
            state["w"].append(torch.cat([_X__wgs_copy_dx(weights["w13"][e], weights["w13_sf"][e], _X__kperm_rows(rowsA))
                                         for e in range(lo, lo + cnt)]))
""")
out = py[0] + src + py[1]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_WGSDX =", dflt)
