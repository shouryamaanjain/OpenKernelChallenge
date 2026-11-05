"""Add W-stage instrumentation (g_wd / g_wd2 + get_wd / get_wd2 / clear_wd) to a v45-lineage submission.
usage: python tools/add_wd.py in.py out.py module_suffix"""
import sys, re
s = open(sys.argv[1]).read()
def R(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:160])
    s = s.replace(a, b)
R("""#ifdef MOE_TRACE
__device__ unsigned long long g_trace[132 * 128];""", """__device__ unsigned long long g_wd[132 * 8 * 8];
__device__ unsigned long long g_wd2[132 * 8 * 4];
#ifdef MOE_TRACE
__device__ unsigned long long g_trace[132 * 128];""")
R("""#else
#pragma unroll 1
  for (int st = 0; st < NST; st++) {
    const int n = n0 + st, slot = n % NSLOT;
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(70 + 2 * st);  // stage: start waiting
#endif
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)""", """#else
  uint32_t c_wait = 0, c_comp = 0, c_drain = 0, c_arr = 0;
#pragma unroll 1
  for (int st = 0; st < NST; st++) {
    const int n = n0 + st, slot = n % NSLOT;
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(70 + 2 * st);  // stage: start waiting
#endif
    const uint32_t t0 = clock();
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
    const uint32_t t1 = clock();
    c_wait += t1 - t0;""")
R("""        wg_commit();
        wg_wait<1>();
      }
    }
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
  }
#endif""", """        wg_commit();
        wg_wait<1>();
      }
    }
    const uint32_t t2 = clock();
    wg_wait<0>();
    const uint32_t t3 = clock();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
    const uint32_t t4 = clock();
    c_comp += t2 - t1; c_drain += t3 - t2; c_arr += t4 - t3;
  }
  if (lane == 0) {
    unsigned long long* g = g_wd + (blockIdx.x * NCW + warp) * 8;
    g[0] += c_wait; g[1] += c_comp; g[2] += c_drain; g[3] += c_arr; g[4] += NST;
  }
#endif""")
R("""  float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
  for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
  constexpr int NST = wstages(NV);""", """  const long long tq0 = clock64();
  float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
  for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
  constexpr int NST = wstages(NV);""")
R("""  const int m0 = 8 * wg + wi, m1 = m0 + 4;
#ifdef MOE_PD""", """  const int m0 = 8 * wg + wi, m1 = m0 + 4;
  const long long tq1 = clock64();
#ifdef MOE_PD""")
R("""  epilogue_w<NV>(p, S, d, acc0, d.mt + m0, lane);
  epilogue_w<NV>(p, S, d, acc1, d.mt + m1, lane);""", """  const long long tq2 = clock64();
  epilogue_w<NV>(p, S, d, acc0, d.mt + m0, lane);
  epilogue_w<NV>(p, S, d, acc1, d.mt + m1, lane);
  if (lane == 0) {
    unsigned long long* g2 = g_wd2 + (blockIdx.x * NCW + warp) * 4;
    g2[0] += tq1 - tq0; g2[1] += tq2 - tq1; g2[2] += clock64() - tq2; g2[3] += 1;
  }""")
R("""#ifndef DBG_NOW
    switch (d.nv) {""", """    const long long tw0 = clock64();
#ifndef DBG_NOW
    switch (d.nv) {""")
R("""    n += wstages(d.nv);
#ifdef MOE_TRACE
    if (trw && warp == 0 && lane == 0) TRACEV(117, d.nv);
    seenw = true;
#endif""", """    n += wstages(d.nv);
    const long long tw1 = clock64();
#ifdef MOE_TRACE
    if (trw && warp == 0 && lane == 0) TRACEV(117, d.nv);
    seenw = true;
#endif""")
R("""    post(S, part, bars_s, na++, d, nullptr, warp, lane);
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && item < 100) TRACE(10 + item);
    item++;
#endif
  }
  // stop marker for the reducer""", """    post(S, part, bars_s, na++, d, nullptr, warp, lane);
    if (lane == 0) {
      unsigned long long* g = g_wd + (blockIdx.x * NCW + warp) * 8;
      g[5] += 1; g[6] += tw1 - tw0; g[7] += clock64() - tw1;
    }
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && item < 100) TRACE(10 + item);
    item++;
#endif
  }
  // stop marker for the reducer""")
cu = re.search(r'CUDA_SRC = r"""(.*?)"""', s, re.S).group(1)
wdcu = """
torch::Tensor get_wd() {
  auto t = torch::empty({132 * 8 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_wd, sizeof(unsigned long long) * 132 * 8 * 8, 0, cudaMemcpyDeviceToDevice);
  return t;
}
torch::Tensor get_wd2() {
  auto t = torch::empty({132 * 8 * 4}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_wd2, sizeof(unsigned long long) * 132 * 8 * 4, 0, cudaMemcpyDeviceToDevice);
  return t;
}
void clear_wd() { void* p; cudaGetSymbolAddress(&p, g_wd); cudaMemset(p, 0, sizeof(unsigned long long) * 132 * 8 * 8);
  cudaGetSymbolAddress(&p, g_wd2); cudaMemset(p, 0, sizeof(unsigned long long) * 132 * 8 * 4); }
"""
s = s.replace(cu, cu + wdcu, 1)
s = re.sub(r'load_inline\("muse_moe_(\w+)"', lambda m: 'load_inline("muse_moe_' + m.group(1) + sys.argv[3] + '"', s, count=1)
s = s.replace('cpp_sources=CPP_SRC + (TRACE_CPP if TRACE else ""),', 'cpp_sources=CPP_SRC + (TRACE_CPP if TRACE else "") + "\\ntorch::Tensor get_wd();\\ntorch::Tensor get_wd2();\\nvoid clear_wd();\\n",')
s = s.replace('functions=["moe_forward"] + (["get_trace"] if TRACE else []),', 'functions=["moe_forward", "get_wd", "get_wd2", "clear_wd"] + (["get_trace"] if TRACE else []),')
open(sys.argv[2], 'w').write(s)
print('wrote', sys.argv[2])
