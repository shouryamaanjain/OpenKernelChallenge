"""Patch an external WGS kernel file (var/ext/ext_alygg77_*.py) with OKC_SMW: the WGS static stage ranges are
weighted by each SM's measured streaming rate. The H200 has two fixed SM classes under an all-SM stream (24 SMs ~20%
faster); with equal-cost ranges every phase ends when the slow class finishes. prepare() measures every SM's TMA
stream rate once (untimed: a separate probe module, 2 MB per SM, median of 5) and hands each extension three
cumulative weight tables (alpha 0.3 / 0.6 / 1.0 of the measured excess); -DOKC_SMW=k picks table k. The range index
of a CTA is its SM id (one CTA per SM: grid == SM count and 227 KB of shared memory), checked by the probe (the SM
ids must be exactly 0..G-1, else the tables stay off and the kernel uses its equal split). Stream-K fixup slots
follow the range index. Builds without -DOKC_SMW are unchanged.
usage: python tools/patch_smw.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]
pre, post = full[:_a], full[_b:]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


def prep(old, new, cnt=1):
    global post
    n = post.count(old)
    assert n == cnt, (n, old[:160])
    post = post.replace(old, new)


rep("#ifndef OKC_CSCP\n#define OKC_CSCP 0\n#endif\n",
    "#ifndef OKC_CSCP\n#define OKC_CSCP 0\n#endif\n"
    "#ifndef OKC_SMW\n#define OKC_SMW 0  // WGS: static stage ranges weighted by the SMs' measured stream rates (table k)\n#endif\n")
rep("  __nv_bfloat16* out;\n  unsigned long long* dbg;\n};\n",
    "  __nv_bfloat16* out;\n  unsigned long long* dbg;\n"
    "#if OKC_SMW\n"
    "  int smwon;          // the SM-rate table (c_smw) is valid: SM ids are exactly 0..grid-1, one CTA each\n"
    "#endif\n};\n"
    "#if OKC_SMW\n"
    "// cumulative range weight by SM id (units of 2^-17 of the total: [0] = 0, [G] = 2^17), one table per alpha; in\n"
    "// constant memory, set once by okc_set_smw (a by-value Params array indexed at run time put Params on the stack)\n"
    "__constant__ uint32_t c_smw[3][160];\n"
    "#endif\n")
rep("  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges\n",
    "  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges\n"
    "#if OKC_SMW\n  int wgv;            // WGS: this CTA's range index (its SM id when the table is on, else blockIdx.x)\n"
    "  int wslot[2];       // WGS: per phase, the fixup slot (range index) owning the unit that holds this range's first stage\n#endif\n")
rep("""__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
""", """#if OKC_SMW
// cost position where range c starts: the SM-rate table's cumulative weight (2^-17 units) when valid, else c / G
__device__ __forceinline__ uint32_t wgs_xpos(int smwon, uint32_t tot, int c, int G) {
  return smwon ? (uint32_t)(((unsigned long long)tot * c_smw[OKC_SMW - 1][c]) >> 17) : tot * (uint32_t)c / (uint32_t)G;
}
// range index holding stage s of phase pb: the largest c with xpos(c) < end of stage s (producer warp only: in the
// consumers' inlined phase loop this search spilled at the 96-register cap)
__device__ __forceinline__ int wgs_owner(int smwon, const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  int lo = 0, hi = G;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (wgs_xpos(smwon, tot, mid, G) < xe) lo = mid; else hi = mid; }
  return lo;
}
__device__ __forceinline__ void wgs_range(int smwon, const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, wgs_xpos(smwon, tot, c, G));
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, wgs_xpos(smwon, tot, c + 1, G));
}
#else
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
#endif
""")
rep("__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)\n",
    "#if OKC_SMW\n__device__ void wgs_ranges(const Params& p, Smem& S, int smwon);  // below (needs the cost tables)\n#else\n"
    "__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)\n#endif\n")
rep("  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n",
    "#if OKC_SMW\n  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S, p.smwon);\n#else\n  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n#endif\n")
rep("__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {\n",
    "#if OKC_SMW\n__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S, int smwon) {\n#else\n"
    "__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {\n#endif\n")
rep("""  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
""", """  wgs_prefix(S, nj);
#if OKC_SMW
  int v = blockIdx.x;
  if (smwon) asm volatile("mov.u32 %0, %%smid;\\n" : "=r"(v));
  S.wgv = v;
  wgs_range(smwon, S, nj, 0, v, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(smwon, S, nj, 1, v, gridDim.x, S.wgr[2], S.wgr[3]);
  // a segment that does not start its unit (s0 > 0) can only be the one holding the range's first stage
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb];
    S.wslot[pb] = (g0 & 15) ? wgs_owner(smwon, S, pb, (g0 >> 4) << 4, gridDim.x) : v;  // (xpos: equal split when off)
  }
#else
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
#endif
}
""")
rep("    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));\n",
    "#if OKC_SMW\n"
    "    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? S.wgv : S.wslot[PB]);\n"
    "#else\n"
    "    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));\n"
    "#endif\n")
rep("void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }\n",
    "void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }\n"
    "// OKC_SMW: three cumulative SM-rate tables (alpha 0.3 / 0.6 / 1.0), set once by prepare() after its probe\n"
    "static uint32_t g_smw[3][160];\n"
    "static int g_smwon = 0, g_smwg = 0;\n"
    "void okc_set_smw(std::vector<int64_t> flat, int64_t G, int64_t on) {\n"
    "  g_smwon = 0;\n"
    "  if (!on || G <= 0 || G >= 160 || (int64_t)flat.size() != 3 * (G + 1)) return;\n"
    "  for (int t = 0; t < 3; ++t)\n"
    "    for (int c = 0; c <= G; ++c) g_smw[t][c] = (uint32_t)flat[t * (G + 1) + c];\n"
    "  g_smwg = (int)G;\n"
    "#if OKC_SMW\n"
    "  if (cudaMemcpyToSymbol(okc::c_smw, g_smw, sizeof(g_smw)) != cudaSuccess) return;\n"
    "#endif\n"
    "  g_smwon = 1;\n"
    "}\n")
rep("  p.zero = 0;\n",
    "  p.zero = 0;\n"
    "#if OKC_SMW\n"
    "  p.smwon = (g_smwon && g_smwg == (int)grid) ? 1 : 0;\n"
    "#endif\n")
# python side: the probe module, the tables, and every extension gets them
prep("void okc_set_pdl(int64_t on);\n'''\n",
     "void okc_set_pdl(int64_t on);\nvoid okc_set_smw(std::vector<int64_t> flat, int64_t G, int64_t on);\n'''\n")
prep('            functions=["okc_run", "okc_set_pdl"],\n',
     '            functions=["okc_run", "okc_set_pdl", "okc_set_smw"],\n')
prep("        _EXTS[defines].okc_set_pdl(1 if PDL else 0)\n",
     "        _EXTS[defines].okc_set_pdl(1 if PDL else 0)\n"
     "        if _SMW_TAB is not None:\n"
     "            _EXTS[defines].okc_set_smw(_SMW_TAB[0], _SMW_TAB[1], 1)\n")
prep("# ------------------------------------------------------------------ extension\n",
     r'''# ------------------------------------------------------------ OKC_SMW probe
# Per-SM TMA stream rate with every SM streaming (one CTA per SM, 4 x 36 KB bulk-copy ring, 2 MB each; the rate is
# taken from the first landed stage to the last, so the start-up burst is excluded). Untimed, once, in prepare().
SMW_PROBE_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__global__ void __launch_bounds__(32, 1) smw_probe_k(const unsigned char* src, long long per, long long* out) {
  extern __shared__ __align__(128) unsigned char sm[];
  __shared__ __align__(8) unsigned long long bar[4];
  if (threadIdx.x != 0) return;
  uint32_t smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  const int ST = 36864, NS = 4;
  const int nst = (int)(per / ST);
  const unsigned char* s = src + (size_t)blockIdx.x * (size_t)per;
  for (int i = 0; i < NS; ++i)
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"((uint32_t)__cvta_generic_to_shared(&bar[i])) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  unsigned long long t0, tf = 0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  auto issue = [&](int i) {
    const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar[i % NS]);
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + (i % NS) * ST);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(b), "r"(ST) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(d), "l"(s + (size_t)i * ST), "r"(ST), "r"(b) : "memory");
  };
  for (int i = 0; i < NS && i < nst; ++i) issue(i);
  for (int i = 0; i < nst; ++i) {
    const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar[i % NS]);
    const uint32_t par = (uint32_t)((i / NS) & 1);
    uint32_t done = 0;
    while (!done)
      asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }"
                   : "=r"(done) : "r"(b), "r"(par) : "memory");
    if (i == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tf));
    if (i + NS < nst) issue(i + NS);
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  out[blockIdx.x * 4 + 0] = (long long)smid;
  out[blockIdx.x * 4 + 1] = (long long)t0;
  out[blockIdx.x * 4 + 2] = (long long)tf;
  out[blockIdx.x * 4 + 3] = (long long)t1;
}
torch::Tensor smw_probe(torch::Tensor src, int64_t per, int64_t grid) {
  auto out = torch::zeros({grid * 4}, torch::dtype(torch::kInt64).device(src.device()));
  const int smem = 4 * 36864;
  cudaFuncSetAttribute(smw_probe_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  smw_probe_k<<<(unsigned)grid, 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      (const unsigned char*)src.data_ptr(), (long long)per, (long long*)out.data_ptr());
  return out;
}
"""
SMW = True  # measure the SMs' stream rates in prepare() (the tables are used only by -DOKC_SMW=k builds)
SMW_ALPHAS = (0.3, 0.6, 1.0)
_SMW_TAB = None   # (flat tables, G) once measured: every extension built afterwards gets them in _ext
SMW_INFO = {}


def _smw_measure(state):
    """Measure the per-SM stream rates and build the cumulative tables (None if unusable)."""
    global _SMW_TAB
    try:
        G = int(state["grid"])
        srcw = state["w"][12] if len(state["w"]) > 12 else state["w"][0]
        per = 2 << 20
        if srcw.numel() * srcw.element_size() < G * per or G >= 160:
            SMW_INFO["err"] = "small"
            return None
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        m = load_inline(name=f"okc_smw_probe_v1_sm{arch}", cpp_sources="#include <torch/extension.h>\ntorch::Tensor smw_probe(torch::Tensor src, int64_t per, int64_t grid);",
                        cuda_sources=SMW_PROBE_SRC, functions=["smw_probe"],
                        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
        reps = []
        for _ in range(5):
            o = m.smw_probe(srcw, per, G).view(G, 4).cpu()
            ids = o[:, 0].tolist()
            if sorted(ids) != list(range(G)):
                SMW_INFO["err"] = "smid"
                return None
            r = torch.zeros(G, dtype=torch.float64)
            r[o[:, 0]] = (per - 36864) / (o[:, 3] - o[:, 2]).double().clamp(min=1.0)
            reps.append(r)
        torch.cuda.synchronize()
        r = torch.stack(reps).median(0).values
        r = r / r.mean()
        SMW_INFO["rel"] = r.tolist()
        print(f"smw probe: {G} SMs, relative stream rate min {r.min():.3f} max {r.max():.3f}, "
              f">1.05: {int((r > 1.05).sum())}, <0.95: {int((r < 0.95).sum())}, "
              f"fast ids {[i for i in range(G) if r[i] > 1.05]}", flush=True)
        flat = []
        for a in SMW_ALPHAS:
            w = 1.0 + a * (r - 1.0)
            cum = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(w, 0)])
            cum = (cum / cum[-1] * (1 << 17)).round().long()
            cum[0] = 0
            cum[-1] = 1 << 17
            flat += cum.tolist()
        _SMW_TAB = (flat, G)
        return _SMW_TAB
    except Exception as e:  # the kernel falls back to its equal split
        SMW_INFO["err"] = repr(e)[:200]
        return None


# ------------------------------------------------------------------ extension
''')
prep("    for d in mods:\n        _ext(d)\n    torch.cuda.synchronize()\n",
     "    for d in mods:\n        _ext(d)\n    torch.cuda.synchronize()\n"
     "    if SMW and _wgs_on() and _smw_measure(state) is not None:\n"
     "        for _m in _EXTS.values():\n"
     "            _m.okc_set_smw(_SMW_TAB[0], _SMW_TAB[1], 1)\n")
open(sys.argv[2], "w").write(pre + src + post)
print("patched ->", sys.argv[2])
