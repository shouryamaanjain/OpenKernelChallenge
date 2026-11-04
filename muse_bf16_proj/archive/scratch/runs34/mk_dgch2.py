# <dst> = <src> + dg CH2: two k-blocks per ring stage (one 3D x copy of [2][MT][64] + one 3D W copy of [2][NC][64]) for
# qkv m=128 ('dg', 128, 80, 4, 20000 + code). Why: TMA keeps ~8 bulk copies in flight per SM (scratch/runs34/tmacap.py);
# the H200 dg qkv m=128 loop paces ~0.29 us per 26 KB k-block (~90 GB/s per SM = 8 copies x 13 KB / ~1.15 us), the same
# ceiling as og o m=128. CH2 halves the copies per byte. x / W viewed as [KB][rows][64] (dims {64, rows, K / 64},
# strides {K * 2, 128} B), boxes (64, MT / NC, 2): each lands as two consecutive 128B-swizzled k-block tiles.
#   python3 scratch/runs34/mk_dgch2.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
a = s.index("namespace dg {"); b = s.index("}  // namespace dg", a)
body = s[a:b]
def sb1(old, new):
    global body
    assert body.count(old) == 1, (body.count(old), old[:120]); body = body.replace(old, new)
sb1("DEV void wg_fence()", '''DEV void tma_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
DEV void wg_fence()''')
sb1('''template <int MT, int NC, int CL, int STG, bool PUSH = false>
struct Geo {
  static constexpr int XT = MT * 128;          // x tile: MT tokens x 64 k (bf16), 128B swizzle; multiple of 1024
  static constexpr int WT = NC * 128;          // W tile: NC rows x 64 k; multiple of 1024 (NC % 8 == 0)
  static constexpr int STAGE = XT + WT;''',
'''template <int MT, int NC, int CL, int STG, bool PUSH = false, int CH = 1>
struct Geo {
  static constexpr int XT = MT * 128;          // x tile: MT tokens x 64 k (bf16), 128B swizzle; multiple of 1024
  static constexpr int WT = NC * 128;          // W tile: NC rows x 64 k; multiple of 1024 (NC % 8 == 0)
  static constexpr int STAGE = CH * (XT + WT); // CH k-blocks per stage: CH x tiles, then CH W tiles (mk_dgch2.py)''')
sb1('''template <int MT, int NC, int CL, int STG, bool PUSH = false, int RS = 0, int SG = 0>
__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)''',
'''template <int MT, int NC, int CL, int STG, bool PUSH = false, int RS = 0, int SG = 0, int CH = 1>
__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)''')
sb1("  using GG = Geo<MT, NC, CL, STG, PUSH>;\n  constexpr int TPR = GG::TPR, NCH = NC / 8;",
    "  using GG = Geo<MT, NC, CL, STG, PUSH, CH>;\n  constexpr int TPR = GG::TPR, NCH = NC / 8;\n  const int NSG = KS / CH;   // ring stages of the K range")
sb1('''    mbar_expect_tx(bar, GG::STAGE);
    tma_2d(sb + slot * GG::STAGE, &xmap, (kb0 + s) * 64, t0, bar);
    if (pk) tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, 0, (tile * (KS * CL) + kb0 + s) * NC, bar);   // packed: contiguous
    else tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, (kb0 + s) * 64, n0, bar);''',
'''    mbar_expect_tx(bar, GG::STAGE);
    if constexpr (CH == 2) {   // 3D maps (dg_run): x [KB][m][64] box (64, MT, 2), W [KB][N][64] box (64, NC, 2)
      tma_3d(sb + slot * GG::STAGE, &xmap, 0, t0, kb0 + 2 * s, bar);
      tma_3d(sb + slot * GG::STAGE + 2 * GG::XT, &wmap, 0, n0, kb0 + 2 * s, bar);
    } else {
    tma_2d(sb + slot * GG::STAGE, &xmap, (kb0 + s) * 64, t0, bar);
    if (pk) tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, 0, (tile * (KS * CL) + kb0 + s) * NC, bar);   // packed: contiguous
    else tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, (kb0 + s) * 64, n0, bar);
    }''')
sb1('''      issue(0);
      __nanosleep(SG);
      for (int s = 1; s < STG && s < KS; s++) issue(s);
    } else {
      for (int s = 0; s < STG && s < KS; s++) issue(s);
    }''', '''      issue(0);
      __nanosleep(SG);
      for (int s = 1; s < STG && s < NSG; s++) issue(s);
    } else {
      for (int s = 0; s < STG && s < NSG; s++) issue(s);
    }''')
sb1('''      for (int s = STG; s < KS; s++) {
        mbar_wait(s2u(&empty[s % STG]), ((s / STG) - 1) & 1);
        issue(s);
      }''', '''      for (int s = STG; s < NSG; s++) {
        mbar_wait(s2u(&empty[s % STG]), ((s / STG) - 1) & 1);
        issue(s);
      }''')
old_c = '''    for (int s = 0; s < KS; s++) {
      const int slot = s % STG;
      mbar_wait(s2u(&full[slot]), (s / STG) & 1);
      if (s == 0) { DG_TS(1) }
      const uint32_t xa = sb + slot * GG::STAGE + cw * 64 * 128;
      const uint32_t wa = sb + slot * GG::STAGE + GG::XT;
      if constexpr (RS) {'''
assert body.count(old_c) == 1
body = body.replace(old_c, '''    for (int s = 0; s < (CH == 2 ? NSG : 0); s++) {   // CH2 stages (mk_dgch2.py): both k-blocks' A fragments in
      const int slot = s % STG;                       // distinct registers, one fence, 8 wgmma, one commit
      mbar_wait(s2u(&full[slot]), (s / STG) & 1);
      if (s == 0) { DG_TS(1) }
      const uint32_t base = sb + slot * GG::STAGE;
      if constexpr (RS) {
        const int lw = (tid & 127) >> 5, ll = tid & 31;
        const int row = lw * 16 + (ll & 7) + ((ll >> 3) & 1) * 8;
        uint32_t af2[2][4][4];
#pragma unroll
        for (int kk = 0; kk < 2; kk++)
#pragma unroll
          for (int k = 0; k < 4; k++) ldsm_x4(af2[kk][k], base + kk * GG::XT + cw * 64 * 128 + row * 128 + ((((2 * k) + (ll >> 4)) ^ (row & 7)) << 4));
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 2; kk++)
#pragma unroll
          for (int k = 0; k < 4; k++) wgmma_rs<NC>(acc, af2[kk][k], make_desc(base + 2 * GG::XT + kk * GG::WT + k * 32), ((2 * s + kk) | k) != 0);
      } else {
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 2; kk++)
#pragma unroll
          for (int k = 0; k < 4; k++) wgmma_ss<NC>(acc, make_desc(base + kk * GG::XT + cw * 64 * 128 + k * 32), make_desc(base + 2 * GG::XT + kk * GG::WT + k * 32), ((2 * s + kk) | k) != 0);
      }
      wg_commit();
      wg_wait<1>();
      if (s > 0 && (tid & 127) == 0) mbar_arrive(s2u(&empty[(s - 1) % STG]));
    }
    for (int s = 0; s < (CH == 1 ? KS : 0); s++) {
      const int slot = s % STG;
      mbar_wait(s2u(&full[slot]), (s / STG) & 1);
      if (s == 0) { DG_TS(1) }
      const uint32_t xa = sb + slot * GG::STAGE + cw * 64 * 128;
      const uint32_t wa = sb + slot * GG::STAGE + GG::XT;
      if constexpr (RS) {''')
s = s[:a] + body + s[b:]
# host: 3D maps + instantiations (code = STG + 1100 + 20000 for push + RS + CH2)
old = '''#define DGXS(mt, nc, cl, stg, push, code, rs, sg)                                                                       \\
  if (MT == mt && NC == nc && CL == cl && STG == code) {                                                            \\
    using GG = dg::Geo<mt, nc, cl, stg, push>;                                                                      \\
    auto kf = dg::kern<mt, nc, cl, stg, push, rs, sg>;                                                                  \\'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, '''#define DGXS(mt, nc, cl, stg, push, code, rs, sg) DGXC(mt, nc, cl, stg, push, code, rs, sg, 1)
#define DGXC(mt, nc, cl, stg, push, code, rs, sg, ch)                                                                  \\
  if (MT == mt && NC == nc && CL == cl && STG == code) {                                                            \\
    using GG = dg::Geo<mt, nc, cl, stg, push, ch>;                                                                  \\
    auto kf = dg::kern<mt, nc, cl, stg, push, rs, sg, ch>;                                                            \\
    if (ch == 2) {   /* mk_dgch2.py: 3D views [KB][rows][64] of x and W, boxes (64, MT / NC, 2) */                     \\
      TORCH_CHECK(!pk && (K / 64 / cl) % 2 == 0, "dg CH2: plain W and an even k-block count per rank");              \\
      cuuint64_t xd[3] = {64, (cuuint64_t)m, (cuuint64_t)(K / 64)}, wd[3] = {64, (cuuint64_t)N, (cuuint64_t)(K / 64)};  \\
      cuuint64_t ss_[2] = {(cuuint64_t)K * 2, 128};                                                                 \\
      cuuint32_t xb[3] = {64, (cuuint32_t)mt, 2}, wb[3] = {64, (cuuint32_t)nc, 2}, ee[3] = {1, 1, 1};                \\
      CUresult r1 = og_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), xd, ss_, xb, ee,          \\
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE); \\
      CUresult r2 = og_get_encode()(&wmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, w.data_ptr(), wd, ss_, wb, ee,          \\
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE); \\
      TORCH_CHECK(r1 == CUDA_SUCCESS && r2 == CUDA_SUCCESS, "dg CH2: 3D tensor maps failed ", (int)r1, " ", (int)r2); \\
    }                                                                                                               \\''')
old2 = "  DGPR(128, 80, 4, 7) DGPRS(128, 80, 4, 7, 1) DGPRS(128, 80, 4, 7, 2)\n"
assert s.count(old2) == 1
s = s.replace(old2, old2 + "  DGXC(128, 80, 4, 3, true, 21103, 1, 0, 2) DGXC(128, 80, 4, 2, true, 21102, 1, 0, 2)   // CH2 (mk_dgch2.py)\n")
# dg_map / og_get_encode order: og_get_encode must be visible in dg_run (dg precedes og in the file) -> forward declare
fwd = "static PFN_cuTensorMapEncodeTiled_v12000 og_get_encode();\n"
i_dgrun = s.index("void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg) {")
s = s[:i_dgrun] + fwd + s[i_dgrun:]
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
for c in [('dg', 128, 80, 4, 21103), ('dg', 128, 80, 4, 21102)]:
    if c not in cd[('qkv_gate', 128)]: cd[('qkv_gate', 128)] = list(cd[('qkv_gate', 128)]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'qkv m=128:', cd[('qkv_gate', 128)])
