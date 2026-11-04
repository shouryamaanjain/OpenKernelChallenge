# v166 = <src> + rtzy TL (OPT bit 4096): the router m=256 / m=128 rtzy kernel loads its stages with TMA (one helper thread,
# per stage one 16 KB 2D x copy + one 4D W copy of the RW m64 tiles) instead of 16 B cp.async from every loader thread.
# Why: TMA keeps ~8 bulk copies in flight per SM and its rate follows the copy size (scratch/runs34/tmacap.py); the H200
# timeline (probe_tl128) has rtzy pacing ~80 GB/s per SM (0.4 us per 32 KB k-block) with a late first k-block (2.05 us),
# ~0.8 us above its compute-only loop. Consumers, epoch protocol and epilogue are unchanged; in TL mode the consumers
# release slots through the empty barriers (count NCT) and helper warp 1 lane 0 issues every stage (refills included).
#   python3 scratch/runs34/mk_rtzyt.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
a = s.index("namespace rtzy {"); b = s.index("}  // namespace rtzy", a)
body = s[a:b]
def sub1b(old, new):
    global body
    assert body.count(old) == 1, (body.count(old), old[:100]); body = body.replace(old, new)
# TMA helpers
sub1b("DEV long long gtime()",
      '''DEV void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma4d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, int c3, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar) : "memory");
}
DEV void mbar_expect_tx2(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV long long gtime()''')
# kernel signature: tensor maps first
sub1b('''kern(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wp, float* __restrict__ out, unsigned* __restrict__ tick,
     unsigned* __restrict__ ready, int m, long long* __restrict__ tl) {
  using GG = Geo<RW, KBC, STG, NH, LDR, CL>;''',
      '''kern(const __grid_constant__ CUtensorMap xmapT, const __grid_constant__ CUtensorMap wmapT,
     const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wp, float* __restrict__ out, unsigned* __restrict__ tick,
     unsigned* __restrict__ ready, int m, long long* __restrict__ tl) {
  using GG = Geo<RW, KBC, STG, NH, LDR, CL>;
  constexpr bool TLD = OPT & 4096;   // TMA stage loads (mk_rtzyt.py)''')
sub1b("    for (int j = 0; j < NS; j++) { mbar_init(s2u(&full[j]), NLD); mbar_init(s2u(&empty[j]), NCT); }",
      "    for (int j = 0; j < NS; j++) { mbar_init(s2u(&full[j]), TLD ? 1 : NLD); mbar_init(s2u(&empty[j]), NCT); }")
# helpers: in TL mode helper warp 1 lane 0 issues every stage (waits on the empty barriers for refills); no cp.async
old_h = "    if (LDR != 0) {\n      if (OPT & 1024) {"
assert body.count(old_h) == 1
body = body.replace(old_h, '''    if (TLD) {
      if (hw == 1 && hl == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmapT) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmapT) : "memory");
        for (int j = 0; j < KBC; j++) {
          const int slot = j % NS;
          if (j >= NS) mbar_wait(s2u(&empty[slot]), ((j / NS) - 1) & 1);
          const uint32_t st_ = sb + slot * GG::STAGE, fb = s2u(&full[slot]);
          mbar_expect_tx2(fb, GG::XT + RW * GG::WT);
          tma2d(st_, &xmapT, (kb0 + j) * 64, t0, fb);
          tma4d(st_ + GG::XT, &wmapT, 0, 0, kb0 + j, rg * RW, fb);
        }
      }
    } else if (LDR != 0) {
      if (OPT & 1024) {''')
# consumers: no cp.async issue in TL mode; release by empty-barrier arrivals only
sub1b("  if (LDR == 0 || LDR == 2) {\n    if (OPT & 1024) { issue_all(tid, 0, 1, false); __nanosleep(300); issue_all(tid, 1, NS, false); }",
      "  if (!TLD && (LDR == 0 || LDR == 2)) {\n    if (OPT & 1024) { issue_all(tid, 0, 1, false); __nanosleep(300); issue_all(tid, 1, NS, false); }")
old_r = '''    if (NS < KBC && j >= 1 && j - 1 + NS < KBC) {
      if (LDR == 1 || LDR == 2) mbar_arrive(s2u(&empty[(j - 1) % NS]));
      if (LDR != 1) {'''
assert body.count(old_r) == 1
body = body.replace(old_r, '''    if (NS < KBC && j >= 1 && j - 1 + NS < KBC) {
      if (TLD || LDR == 1 || LDR == 2) mbar_arrive(s2u(&empty[(j - 1) % NS]));
      if (!TLD && LDR != 1) {''')
s = s[:a] + body + s[b:]
# host: tensor maps + launch with them (rtzy_run)
ra = s.index("void rtzy_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,\n")
rb = s.index("\n}\n", ra)
run = s[ra:rb]
old = "  auto st = at::cuda::getCurrentCUDAStream();\n#define RTZYL"
assert run.count(old) == 1
run = run.replace(old, '''  // TL (OPT 4096, mk_rtzyt.py): x [m, 8192] as a 2D map (box 64 k x 128 tokens, rows >= m zero-filled) and the hi / lo
  // pack [8 tiles][128 kb][64 rows][64 k] as a 4D map (box 64 x 64 x 1 x RW): both 128B-swizzled like the cp.async stages
  CUtensorMap xmapT, wmapT;
  memset(&xmapT, 0, sizeof(xmapT)); memset(&wmapT, 0, sizeof(wmapT));
  if (OPT & 4096) {
    cuuint64_t xd[2] = {8192, (cuuint64_t)m}; cuuint64_t xs[1] = {8192 * 2}; cuuint32_t xb[2] = {64, 128}; cuuint32_t xe[2] = {1, 1};
    CUresult r1 = og_get_encode()(&xmapT, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), xd, xs, xb, xe, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    cuuint64_t wd[4] = {64, 64, 128, 8}; cuuint64_t ws[3] = {128, 8192, 1048576}; cuuint32_t wb[4] = {64, 64, 1, (cuuint32_t)RW}; cuuint32_t we[4] = {1, 1, 1, 1};
    CUresult r2 = og_get_encode()(&wmapT, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, wp.data_ptr(), wd, ws, wb, we, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r1 == CUDA_SUCCESS && r2 == CUDA_SUCCESS, "rtzy TL: tensor map encode failed ", (int)r1, " ", (int)r2);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define RTZYL''')
run = run.replace("kf<<<G, GG::NTH, GG::SMEM, st>>>((const __nv_bfloat16*)x.data_ptr(),", "kf<<<G, GG::NTH, GG::SMEM, st>>>(xmapT, wmapT, (const __nv_bfloat16*)x.data_ptr(),")
run = run.replace("cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const __nv_bfloat16*)x.data_ptr(),", "cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmapT, wmapT, (const __nv_bfloat16*)x.data_ptr(),")
assert run.count("xmapT, wmapT, (const __nv_bfloat16*)x.data_ptr()") == 2
s = s[:ra] + run + s[rb:]
# instantiations + candidates
m_ = re.search(r"#define RTZY_LIST (.*)\n", s)
assert m_ and s.count("#define RTZY_LIST ") == 2   # the generated list + the #ifndef default
first = s.index("#define RTZY_LIST ")
line_end = s.index("\n", first)
s = s[:line_end] + " RTZYL(2, 8, 7, 2, 3, 1, 0, 4737) RTZYL(2, 8, 6, 2, 3, 1, 0, 4737) RTZYL(1, 8, 8, 1, 3, 1, 0, 4737)" + s[line_end:]
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
adds = [(('router', 256), ('rtzy', 2, 8, 7, 2, 3, 1, 0, 4737)), (('router', 256), ('rtzy', 2, 8, 6, 2, 3, 1, 0, 4737)),
        (('router', 128), ('rtzy', 1, 8, 8, 1, 3, 1, 0, 4737))]
for k, c in adds:
    if c not in cd[k]: cd[k] = list(cd[k]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
i = s.index("\nTUNE_MARGIN = "); j = s.index("\n", i + 1)
s = s[:i] + "\nTUNE_MARGIN = 0.1   # v166: v164 + rtzy TL (TMA stage loads) twins for router m=128 / 256 (mk_rtzyt.py)" + s[j:]
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'router 128:', cd[('router', 128)], '256:', cd[('router', 256)])
