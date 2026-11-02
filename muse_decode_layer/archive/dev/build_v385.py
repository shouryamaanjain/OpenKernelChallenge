"""v385 = v384 + LFPF (knob _LFPF = min T, default 129): lfin (XMOE's combine kernel, latency-bound) L2-prefetches the
second boundary's s1 rows (T x 32 KB, evict_last) before its PDL wait. At T > 128 the unpooler is cuBLAS (no early
trigger), so bnd7 #2 starts only after it and its pre-wait s1 loads were cold DRAM reads (~2 us at T = 256).
usage: python dev/build_v385.py SRC(v384) OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rep("""    const int* __restrict__ lo_ptr, int nloc, int ytok) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[16][8];""", """    const int* __restrict__ lo_ptr, int nloc, int ytok, const float* __restrict__ pf, int pfn) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[16][8];
  if (pf != nullptr && tid == 0) {   // v385: s1 rows of the next boundary into L2 (written long before this launch)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    for (int tk = blockIdx.x; tk < pfn; tk += gridDim.x)
      asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"(pf + (size_t)tk * 8192), "r"(32768), "l"(pol) : "memory");
  }""")
rep("""void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M, int64_t lfk, torch::Tensor ids,
             torch::Tensor lo_t, int64_t nloc, int64_t ytok) {""", """void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M, int64_t lfk, torch::Tensor ids,
             torch::Tensor lo_t, int64_t nloc, int64_t ytok, torch::Tensor pf) {""")
rep("""(const int*)ids.data_ptr(), (const int*)lo_t.data_ptr(), (int)nloc, (int)(ytok && g_okc_ytok));""",
    """(const int*)ids.data_ptr(), (const int*)lo_t.data_ptr(), (int)nloc, (int)(ytok && g_okc_ytok),
                     pf.numel() >= 8192 ? (const float*)pf.data_ptr() : (const float*)nullptr, (int)(pf.numel() / 8192));""")
rep("""void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M, int64_t lfk, torch::Tensor ids,
             torch::Tensor lo_t, int64_t nloc, int64_t ytok);""", """void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M, int64_t lfk, torch::Tensor ids,
             torch::Tensor lo_t, int64_t nloc, int64_t ytok, torch::Tensor pf);""")
rep("def _xmoe_run(st, pn, ids, wts, moe, data, T):\n", "def _xmoe_run(st, pn, ids, wts, moe, data, T, pf=None):\n")
rep("""            xe.okc_fin(scr, wts[m0:m1], moe[m0:m1], m1 - m0, _LFK, ids[m0:m1], data["local_start"], xs["cnt"], 1 if _YTOK else 0)""",
    """            xe.okc_fin(scr, wts[m0:m1], moe[m0:m1], m1 - m0, _LFK, ids[m0:m1], data["local_start"], xs["cnt"], 1 if _YTOK else 0,
                       pf if (pf is not None and m1 == T) else _NOZERO[0])""")
rep("""            _xmoe_run(st, pn, ids, wts, moe, data, T)\n        elif hy:""",
    """            _xmoe_run(st, pn, ids, wts, moe, data, T, s1 if (_LFPF and T >= _LFPF) else None)\n        elif hy:""")
rep("_M8FR = int(os.environ.get(\"MUSE_M8FR\", \"1\"))   # v384: T = 1 routing + pre-expert norm inside moe8 (no moeprep)\n",
    "_M8FR = int(os.environ.get(\"MUSE_M8FR\", \"1\"))   # v384: T = 1 routing + pre-expert norm inside moe8 (no moeprep)\n"
    "_LFPF = int(os.environ.get(\"MUSE_LFPF\", \"129\"))   # v385: lfin L2-prefetches s1 when T >= this (0 = off)\n")
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
