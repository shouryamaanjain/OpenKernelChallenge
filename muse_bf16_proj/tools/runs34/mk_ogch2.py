# exp50 = <src> + og CH2 (abl bit 16384): two k-blocks per ring stage for o m=128 / 256 (one 16 KB packed-W bulk copy +
# one 3D x copy of 2 x 64 k per stage) instead of one (8 KB W + 16 / 32 KB x). Why: TMA keeps only ~8 bulk copies in
# flight per SM (scratch/runs34/tmacap.py), so og's 2 copies per 24 KB stage hold ~96 KB in flight; the H200 timeline
# (probe_tl128) paces og o m=128 at 0.27 us per k-block, above both its smem (~0.21) and DRAM (~0.23) bounds. CH2 doubles
# the bytes per copy. kern_ch2 = og::kern restricted to NWG = KQ = MW = CL = 1, WP = 1; the 3D x map rides in the wmap
# slot (unused at WP = 1). x tile kk of a stage sits at + kk * xbytes (box rows = ceil8(m), 1024 B aligned).
#   python3 scratch/runs34/mk_ogch2.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:100]); s = s.replace(old, new)
KERN = r'''
// og CH2 (mk_ogch2.py): two k-blocks per stage, NWG = KQ = MW = CL = 1, WP = 1. wmap3 = x viewed as [KB][m][64].
DEV void tma_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
template <int NT, int STG, int KB>
struct GeoC2 {
  static constexpr int WT = 64 * 128, XT = NT * 128, STAGE = 2 * (WT + XT), RING = STG * STAGE, NSG = KB / 2;
  static constexpr int OUT = NT * 128;
  static constexpr bool SEP = 1024 + RING + OUT + 2 * STG * 8 + 64 <= 232448;
  static constexpr int OUT0 = SEP ? RING : 0;
  static constexpr int BODY = SEP ? RING + OUT : RING;
  static constexpr int SMEM = 1024 + BODY + 2 * STG * 8 + 64;
  static constexpr int THREADS = 128 + 32;
  static_assert(NT % 16 == 0 && NT <= 256 && KB % 2 == 0 && STG <= KB / 2 && SMEM <= 232448, "og CH2 geometry");
};
template <int NT, int STG, int KB, int abl>
__global__ void __launch_bounds__(160, 1)
kern_ch2(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap xmap3, const __grid_constant__ CUtensorMap omap,
         const __nv_bfloat16* __restrict__ wpk, long long* __restrict__ dbg, int xbytes) {
  using GG = GeoC2<NT, STG, KB>;
  constexpr int TN = NT, NSG = GG::NSG;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::BODY);
  uint64_t* empty = full + STG;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x, r0 = cta * 64, ty = blockIdx.y, t0 = ty * NT;
  const uint32_t SB = 2 * (GG::WT + xbytes);   // bytes landing per stage
  if (warp == 4 && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap3) : "memory");
    for (int q = 0; q < STG; q++) { mbar_init(s2u(&full[q]), 1); if (STG < NSG) mbar_init(s2u(&empty[q]), 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    for (int q = 0; q < STG; q++) {
      const uint32_t bar = s2u(&full[q]), dst = sb + q * GG::STAGE;
      mbar_expect_tx(bar, SB);
      bulk_g2s_h(dst, wpk + ((size_t)cta * KB + 2 * q) * 4096, 2 * 8192, bar, pol);
      tma_3d(dst + 2 * GG::WT, &xmap3, 0, t0, 2 * q, bar);
    }
  }
  __syncthreads();
  if (warp == 4) {
    if (STG < NSG && lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int q = STG; q < NSG; q++) {
        const int slot = q % STG;
        mbar_wait(s2u(&empty[slot]), ((q / STG) - 1) & 1);
        const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
        mbar_expect_tx(bar, SB);
        bulk_g2s_h(dst, wpk + ((size_t)cta * KB + 2 * q) * 4096, 2 * 8192, bar, pol);
        tma_3d(dst + 2 * GG::WT, &xmap3, 0, t0, 2 * q, bar);
      }
    }
    return;
  }
  float acc[TN / 2];
#pragma unroll
  for (int i = 0; i < TN / 2; i++) acc[i] = 0.f;
#pragma unroll 1
  for (int q = 0; q < NSG; q++) {
    const int slot = q % STG;
    mbar_wait(s2u(&full[slot]), (q / STG) & 1);
    const uint32_t base = sb + slot * GG::STAGE;
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const uint32_t wa = base + kk * GG::WT, xa = base + 2 * GG::WT + kk * xbytes;
#pragma unroll
      for (int k = 0; k < 4; k++) wgmma_ss<TN>(acc, make_desc(wa + k * 32), make_desc(xa + k * 32), 1);
    }
    wg_commit();
    if (STG < NSG) {
      wg_wait<1>();
      if (q > 0 && tid == 0 && q - 1 < NSG - STG) mbar_arrive(s2u(&empty[(q - 1) % STG]));
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < TN / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (!GG::SEP) asm volatile("bar.sync 1, 128;" ::: "memory");   // the output tile aliases the ring
  unsigned char* ot = smem + GG::OUT0;
  const int w4 = warp & 3;
  const int mi = lane >> 3, rh = mi & 1, tb = mi >> 1, i8 = lane & 7;
#pragma unroll
  for (int j = 0; j < TN / 8; j += 2) {
    uint32_t p0, p1, p2, p3;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(acc[4 * j + 1]), "f"(acc[4 * j + 0]));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(acc[4 * j + 3]), "f"(acc[4 * j + 2]));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p2) : "f"(acc[4 * j + 5]), "f"(acc[4 * j + 4]));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p3) : "f"(acc[4 * j + 7]), "f"(acc[4 * j + 6]));
    const int t = 8 * (j + tb) + i8;
    const uint32_t addr = s2u(ot) + t * 128 + (((2 * w4 + rh) ^ (t & 7)) << 4);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 2, 128;" ::: "memory");
  if (tid == 0) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"((uint64_t)&omap), "r"(r0), "r"(t0), "r"(sb + GG::OUT0) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
  (void)dbg;
}
'''
# insert kern_ch2 at the end of the first og namespace (the og kernel's)
i = s.index("}  // namespace og\n")
s = s[:i] + KERN + s[i:]
# launcher: CH2 path before the generic OG_LIST dispatch
old = "  OG_LIST\n  TORCH_CHECK(false, \"og: no instantiation NT=\", NT"
assert s.count(old) == 1
new = '''  if (abl & 16384) {   // og CH2 (mk_ogch2.py)
    TORCH_CHECK(WP == 1 && NWG == 1 && KQ == 1 && MW == 1 && CL == 1, "og CH2: WP 1, NWG / KQ / MW / CL 1");
    CUtensorMap xmap3;
    {
      cuuint64_t d3[3] = {64, (cuuint64_t)m, (cuuint64_t)(K / 64)};
      cuuint64_t s3[2] = {(cuuint64_t)K * 2, 128};
      cuuint32_t b3[3] = {64, (cuuint32_t)xrows, 2};
      cuuint32_t e3[3] = {1, 1, 1};
      CUresult r3 = og_get_encode()(&xmap3, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), d3, s3, b3, e3,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r3 == CUDA_SUCCESS, "og CH2: 3D x tensor map failed ", (int)r3);
    }
#define OGC2(nt, stg, ab)                                                                                             \\
    if (NT == nt && STG == stg && abl == ab && K == 1024) {                                                           \\
      using GG = og::GeoC2<nt, stg, 16>;                                                                              \\
      auto kf = og::kern_ch2<nt, stg, 16, ab>;                                                                        \\
      static bool init = false;                                                                                       \\
      if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \\
      kf<<<dim3(N / 64, (m + nt - 1) / nt), GG::THREADS, GG::SMEM, st>>>(xmap, xmap3, omap, (const __nv_bfloat16*)w.data_ptr(), dp, xrows * 128); \\
      cudaError_t e = cudaGetLastError();                                                                             \\
      TORCH_CHECK(e == cudaSuccess, "og CH2 launch: ", cudaGetErrorString(e));                                        \\
      return;                                                                                                         \\
    }
    OGC2(128, 4, 16384) OGC2(128, 3, 16384) OGC2(256, 2, 16384)
#undef OGC2
    TORCH_CHECK(false, "og CH2: no instantiation NT=", NT, " STG=", STG);
  }
''' + old
s = s.replace(old, new)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
adds = [(('o', 128), ('og', 128, 1, 1, 4, 1, 16384)), (('o', 128), ('og', 128, 1, 1, 3, 1, 16384)), (('o', 256), ('og', 256, 1, 1, 2, 1, 16384))]
for k, c in adds:
    if c not in cd[k]: cd[k] = list(cd[k]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; o m=128:', cd[('o', 128)], 'o m=256:', cd[('o', 256)])
