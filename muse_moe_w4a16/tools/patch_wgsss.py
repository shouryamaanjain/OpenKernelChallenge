"""WGSSS: the external WGS kernel's W stages through SS wgmma (A from shared memory) instead of RS wgmma.

In the RS loop each warp decodes a word into the A-fragment registers and then issues the HGMMA that reads them; the
two serialize (bench/wgsrep.py: decode + RS-wgmma issue = their sum, a ~13-cycle floor per HGMMA), which makes N >= 16
stages consumer-bound on the H200 (N16 1.12 / N32 1.26 / N64 1.63 us per 36 KB stage vs DRAM 1.04). With WGSSS (token
variants NTT >= 2; NTT 1 keeps MS1's mma.sync) each warp decodes a load group (4 k16 steps) and stores the bf16
fragments with stmatrix into a double-buffered shared A tile of its warpgroup (per k16 step 2 KB: [8-row group][k-group]
[8 rows][16 B], K-major without swizzle, LBO 128 / SBO 256; warp wp holds 8-row groups 2 wp, 2 wp + 1), then
fence.proxy.async + a warpgroup bar.sync, and the warpgroup issues the group's 4 wgmmas with A and B descriptors (one
commit group in flight: the buffer of the group two back has retired). Same products and K order as the RS path.
Shared memory: 4 warpgroups x 16 KB after the x ring (fits the W32 build: OKC_WGSXR 32; not the MAIN build).
-DOKC_WGSSS=1 (default 0). Hybrid file, _X_CUDA_SRC only.
usage: python tools/patch_wgsss.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif",
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_WGSSS\n#define OKC_WGSSS 0  // tools/patch_wgsss.py: SS wgmma (A via shared memory) for NTT >= 2\n#endif")
# SS wgmma wrappers + stmatrix, before wgs_split
mm = []
for ntt in range(2, 9):
    n = 8 * ntt
    acc = ", ".join(f"%{i}" for i in range(4 * ntt))
    outs = ", ".join(f'"{{c}}f"(d[{i // 4}][{i % 4}])' for i in range(4 * ntt))
    mm.append(f'''template <> struct WGSMMA_SS<{ntt}> {{
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint64_t da, uint64_t db) {{
    asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{acc}}}, %{4 * ntt}, %{4 * ntt + 1}, 0, 1, 1, 0, 0;\\n"
                 : {outs.replace("{c}", "=")} : "l"(da), "l"(db));
  }}
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint64_t da, uint64_t db) {{
    asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{acc}}}, %{4 * ntt}, %{4 * ntt + 1}, 1, 1, 1, 0, 0;\\n"
                 : {outs.replace("{c}", "+")} : "l"(da), "l"(db));
  }}
}};''')
rep("__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {",
    "#if OKC_WGSSS\n// WGSSS: m64nNk16 SS wgmma (A and B shared-memory descriptors)\ntemplate <int NTT> struct WGSMMA_SS;\n" + "\n".join(mm) +
    "\n__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {\n"
    "  asm volatile(\"stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\\n\" ::\"r\"(addr), \"r\"(r0), \"r\"(r1), \"r\"(r2), \"r\"(r3) : \"memory\");\n}\n#endif\n"
    "__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {")
# the stage's load-group loop: SS branch
k0 = src.index("#pragma unroll\n    for (int lg = 0; lg < 4; ++lg) {\n      const uint4 cwg = cwn;")
k1 = src.index("#if OKC_CSC && OKC_CSCP\n    if (--rem > 0) {", k0)
orig = src[k0:k1]
ss = r'''#if OKC_WGSSS
    if constexpr (!(OKC_MS1 && NTT == 1)) {
      // WGSSS: decode a load group into this warpgroup's shared A tile (buffer agrp & 1), then 4 SS wgmmas
      const uint32_t abase = smem_u32(ring + WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS) + (uint32_t)(wg * 16384);
      const uint32_t aoff = (uint32_t)((2 * wp + ((lane >> 3) & 1)) * 256 + (lane >> 4) * 128 + (lane & 7) * 16);
#pragma unroll
      for (int lg = 0; lg < 4; ++lg) {
        const uint4 cwg = cwn;
        if (lg < 3) {
          cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
        } else if (lane == 0) {
          mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
        }
        const uint32_t ab = abase + (uint32_t)((agrp & 1) * 8192);
#pragma unroll
        for (int js = 0; js < 4; ++js) {
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          const uint32_t sw = js < 2 ? scs.x : scs.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
          stsm_x4(ab + (uint32_t)(js * 2048) + aoff, bmul2l(r0, sgp), bmul2h(r1, sgp), bmul2l(r2, sgp), bmul2h(r3, sgp));
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // generic-proxy stores -> the wgmma's async reads
        asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");    // every warp of the warpgroup stored its rows
        wg_fence();
#pragma unroll
        for (int js = 0; js < 4; ++js) {
          const uint64_t da = wg_desc(ab + (uint32_t)(js * 2048), 128, 256);
          const uint64_t db = xd + (uint64_t)((lg * 4 + js) * 16);
          if (FIRST && lg == 0 && js == 0)
            WGSMMA_SS<NTT>::mma0(d, da, db);
          else
            WGSMMA_SS<NTT>::mma(d, da, db);
        }
        wg_commit();
        wg_wait<1>();  // (the group two back, which read the other buffer, has retired)
        ++agrp;
        if (lg == 0 && prev >= 0) {  // the previous stage's last group retired: its x slot is free
          if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
          prev = -1;
        }
        if (FIRST && lg == (OKC_WGSFCI >> 1) && pd.kind) {
          if (OKC_USEG && wt == 0) { USEG(segi, 5, gtimer()); USEG(segi, 6, (unsigned long long)u | ((unsigned long long)pd.kind << 20)); }
          wgs_flush<PB>(p, S, pd);
          if (OKC_USEG && wt == 0) USEG(segi, 7, gtimer());
        }
      }
    } else
#endif
    {
'''
src = src[:k0] + ss + orig + "    }\n" + src[k1:]
# the segment's group counter (both buffers free at segment start: the previous segment ended with wg_wait<0>)
rep("  uint32_t af[2][GS][4];\n  int prev = -1;  // x slot the last committed group may still read",
    "  uint32_t af[2][GS][4];\n#if OKC_WGSSS\n  int agrp = 0;  // WGSSS: load groups issued this segment (A buffer agrp & 1)\n#endif\n  int prev = -1;  // x slot the last committed group may still read")
# shared memory: the A tiles after the x ring
rep("  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;",
    "  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS + (OKC_WGSSS ? 4 * 16384 : 0);")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
