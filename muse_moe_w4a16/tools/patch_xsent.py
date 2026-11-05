"""Patch the external WGS kernel with OKC_XSENT (off unless -DOKC_XSENT=1): phase A's per-unit doneAs counts become
relaxed atomics (no GPU-scope release: under the weight stream a release.gpu waits for the SM's in-flight loads to
drain, 2-5 us per unit end for the warpgroup, bench/relcost.py), and phase B's x producer validates every x tile it
loads instead: xB holds the 0xFFFF bf16 sentinel (a NaN SwiGLU never writes) wherever this launch's phase A has not
written yet, the producer loads the tile into its slot on a private barrier, scans the job's real token rows for the
sentinel (DPX 16x2 max, all 32 lanes), reloads until clean, then arrives on the consumers' full barrier. Each launch
restores its xB rows to the sentinel after the grid barrier (phase B has read them all); prepare fills xB with it.
Padding rows (tokens past the job's count) are never scanned; their columns are discarded by every epilogue.
usage: python tools/patch_xsent.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]
py = full[_b:]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n",
    "#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n#ifndef OKC_XSENT\n#define OKC_XSENT 0\n#endif\n"
    "#if OKC_XSENT\n#define XS_DONE_ADD \"red.relaxed.gpu.global.add.s32 [%0], %1;\\n\"\n#else\n"
    "#define XS_DONE_ADD \"red.release.gpu.global.add.s32 [%0], %1;\\n\"\n#endif\n")
# doneAs counts (whole units, and a split unit's finisher) without the release
rep("if (wt == 0) asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(p.doneAs + j * 16 + (ub >> 1)), \"r\"(1) : \"memory\");",
    "if (wt == 0) asm volatile(XS_DONE_ADD ::\"l\"(p.doneAs + j * 16 + (ub >> 1)), \"r\"(1) : \"memory\");", cnt=2)
# private 'landed' barriers of the x slots (after the x empty barriers)
rep("  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty\n",
    "  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty\n"
    "                      // (XSENT: BX_E + WGS_NX + xs = slot xs's tile landed, the x producer's own)\n")
rep("    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);\n",
    "    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);\n"
    "#if OKC_XSENT\n    for (int k = BX_E + WGS_NX; k < BX_E + 2 * WGS_NX; ++k) mbar_init(S.bars + k, 1);\n#endif\n")
rep('static_assert(BX_E + WGS_NX <= 24, "WGS barriers");', 'static_assert(BX_E + 2 * WGS_NX <= 24, "WGS barriers");')
# x producer: lane 0 runs phase A as before; under XSENT the other lanes wait for it, then all 32 run phase B's
# validating event loop (wgs_xprod_bsent)
rep("__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {\n",
    "#if OKC_XSENT\n"
    "__device__ __forceinline__ bool xs_test(uint64_t* bar, uint32_t parity) {\n"
    "  uint32_t ok;\n"
    "  asm volatile(\"{\\n .reg .pred p;\\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n\"\n"
    "               : \"=r\"(ok) : \"r\"(smem_u32(bar)), \"r\"(parity) : \"memory\");\n"
    "  return ok != 0;\n"
    "}\n"
    "// XSENT phase B (all 32 lanes, decisions from lane 0): keep up to WGS_NX x tiles in flight (each on its slot's\n"
    "// private 'landed' barrier, issued once the slot is free and the stage's relaxed doneAs hint is complete), validate\n"
    "// the oldest one when it lands (no sentinel in the job's token rows), reload it if stale, and hand clean tiles to the\n"
    "// consumers in order (a plain arrive on the slot's full barrier)\n"
    "__device__ __forceinline__ void wgs_xprod_bsent(const Params& p, Smem& S, unsigned char* xring, int g0, int g1, int n0) {\n"
    "  const int lane = threadIdx.x & 31, nst = g1 - g0, r8 = lane & 7;\n"
    "  uint32_t xlm = 0;  // per slot: parity of its next 'landed' phase\n"
    "  int ii = 0, iv = 0, spins = 0;\n"
    "  auto issue = [&](int i) {\n"
    "    const int gs = g0 + i, u = gs >> 4, st = gs & 15, j = u >> 4, xs = (n0 + i) % WGS_NX;\n"
    "    const int npad = ((S.jC[j] + 7) >> 3) << 3;\n"
    "    if (lane == 0) {\n"
    "      uint64_t* lbar = S.bars + BX_E + WGS_NX + xs;\n"
    "      const uint32_t bytes = (uint32_t)npad * 512u;\n"
    "      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" ::\"r\"(smem_u32(lbar)), \"r\"(bytes) : \"memory\");\n"
    "      asm volatile(\"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n\"\n"
    "                   ::\"r\"(smem_u32(xring + xs * WGS_XS)), \"l\"(p.xB + (size_t)S.jrow[j] * HD + (size_t)st * npad * 256),\n"
    "                   \"r\"(bytes), \"r\"(smem_u32(lbar)) : \"memory\");\n"
    "    }\n"
    "  };\n"
    "#pragma unroll 1\n"
    "  while (iv < nst) {\n"
    "    bool did = false;\n"

    "    if (iv < ii) {\n"
    "      const int n = n0 + iv, xs = n % WGS_NX;\n"
    "      int landed = 0;\n"
    "      if (lane == 0) landed = xs_test(S.bars + BX_E + WGS_NX + xs, (xlm >> xs) & 1u);\n"
    "      if (__shfl_sync(0xffffffffu, landed, 0)) {\n"
    "        xlm ^= 1u << xs;\n"
    "        const int gs = g0 + iv, j = (gs >> 4) >> 4;\n"
    "        const int cnt = S.jC[j], npad = ((cnt + 7) >> 3) << 3;\n"
    "        const unsigned char* xsl = xring + xs * WGS_XS;\n"
    "        // chunk 32 i + lane: n-tile i >> 3, row lane & 7 (token 8 (i >> 3) + (lane & 7)); padding rows not scanned\n"
    "        uint32_t mx = 0;\n"
    "#pragma unroll 4\n"
    "        for (int i = 0; i < npad; ++i)\n"
    "          if (((i >> 3) << 3) + r8 < cnt) {\n"
    "            const uint4 v = *reinterpret_cast<const uint4*>(xsl + (32 * i + lane) * 16);\n"
    "            mx = __vimax3_u16x2(mx, v.x, v.y);\n"
    "            mx = __vimax3_u16x2(mx, v.z, v.w);\n"
    "          }\n"
    "        const bool bad = (mx & 0xFFFFu) == 0xFFFFu || (mx >> 16) == 0xFFFFu;\n"
    "        if (__any_sync(0xffffffffu, bad)) {\n"
    "          if (++spins > 4000000) asm volatile(\"trap;\");\n"
    "          __nanosleep(64);\n"
    "          issue(iv);  // reload the stale tile into the same slot (the consumers were not signalled)\n"
    "        } else {\n"
    "          if (lane == 0) asm volatile(\"mbarrier.arrive.shared::cta.b64 _, [%0];\\n\" ::\"r\"(smem_u32(S.bars + BX_F + xs)) : \"memory\");\n"
    "          ++iv;\n"
    "        }\n"
    "        did = true;\n"
    "      }\n"
    "    }\n"
    "    // issue the next tile as soon as its slot is free (no count poll: a load behind the weight stream takes ~1.5 us\n"
    "    // and would hold up the validation of landed tiles; a tile loaded too early is simply reloaded)\n"
    "    if (ii < nst && ii < iv + WGS_NX) {\n"
    "      const int n = n0 + ii, xs = n % WGS_NX;\n"
    "      int ok = 0;\n"
    "      if (lane == 0) ok = n < WGS_NX || xs_test(S.bars + BX_E + xs, ((uint32_t)(n / WGS_NX) & 1u) ^ 1u);\n"
    "      if (__shfl_sync(0xffffffffu, ok, 0)) { issue(ii); ++ii; did = true; }\n"
    "    }\n"
    "    if (!did) __nanosleep(32);\n"
    "  }\n"
    "  if (OKC_DEBUG && lane == 0 && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 32 + 31] = (unsigned long long)spins;\n"
    "}\n"
    "#endif\n"
    "__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {\n")
rep("  WS_JOIN();  // routing tables and this CTA's stage ranges are ready\n  if ((threadIdx.x & 31) != 0) return;\n"
    "  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\n  int xs = 0, n = 0;\n  uint32_t xph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 2; ++pb) {\n",
    "  WS_JOIN();  // routing tables and this CTA's stage ranges are ready\n"
    "#if OKC_XSENT\n"
    "  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\n"
    "  if ((threadIdx.x & 31) == 0) {\n"
    "  int xs = 0, n = 0;\n  uint32_t xph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 1; ++pb) {  // phase A only here\n"
    "#else\n"
    "  if ((threadIdx.x & 31) != 0) return;\n"
    "  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\n  int xs = 0, n = 0;\n  uint32_t xph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 2; ++pb) {\n"
    "#endif\n")
# close phase A for XSENT and run phase B's event loop with every lane
rep("      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }\n    }\n  }\n}\n#if OKC_XFAST\n",
    "      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }\n    }\n  }\n"
    "#if OKC_XSENT\n  }  // lane 0's phase A\n  __syncwarp();\n"
    "  wgs_xprod_bsent(p, S, xring, S.wgr[2], S.wgr[3], S.wgr[1] - S.wgr[0]);\n#endif\n"
    "}\n#if OKC_XFAST\n")
# phase A's xready poll stays an acquire (start-up gather, no stream yet); every lane may run it now
# after the grid barrier: restore this launch's xB rows to the sentinel
rep("  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)\n  {\n",
    "  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)\n"
    "#if OKC_XSENT\n  {  // XSENT: this launch's xB rows back to the sentinel (every phase-B tile load is done)\n"
    "    const size_t n16 = (size_t)S.jrow[S.njF + S.njS] * (HD / 8);\n"
    "    uint4* xb4 = reinterpret_cast<uint4*>(p.xB);\n"
    "    for (size_t i = (size_t)blockIdx.x * NT + tid; i < n16; i += (size_t)gridDim.x * NT) xb4[i] = make_uint4(~0u, ~0u, ~0u, ~0u);\n"
    "  }\n#endif\n  {\n")
# prepare: xB starts as the sentinel
old_py = ("            torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev)]")
assert py.count(old_py) == 1, py.count(old_py)
py = py.replace(old_py, "            _xsent_fill(torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev))]")
old_def = "def _make_scratch(dev):"
assert py.count(old_def) == 1
py = py.replace(old_def, "def _xsent_fill(t):\n    \"\"\"XSENT: xB (the last WGS_XROWS rows) holds the 0xFFFF bf16 sentinel until a launch writes it.\"\"\"\n"
                "    t.view(torch.int16)[(EMAX + WGS_XROWS) * HIDDEN:].fill_(-1)\n    return t\n\n\n" + old_def)
open(sys.argv[2], "w").write(full[:_a] + src + py)
print("patched ->", sys.argv[2])
