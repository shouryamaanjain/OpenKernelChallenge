# clock64 phases of attn8p: gatherer (wtid 0 of WG0), transposer (warp 0 lane 0 of WG1), consumers (wtid 0 of WG2/3)
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'load_inline\("([A-Za-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_lp8p"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long clk() { unsigned long long t; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t) :: \"memory\"); return t; }\n#define TK(i) { const unsigned long long cc = clk(); T[i] += cc - cprev; cprev = cc; }\nDEVI int cluster_rank()", 1)
K8 = s.index("attn8p_kernel(Params p, int chunk) {")
def rep(old, new):
    global s
    i = s.index(old, K8)
    s = s[:i] + new + s[i + len(old):]
# gatherer
rep("""    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<P_PD - 1>();
      fence_async_smem();
      named_bar(1, 128);""", """    unsigned long long T[8] = {0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<P_PD - 1>();
      TK(0);
      fence_async_smem();
      named_bar(1, 128);
      TK(1);""")
rep("""      issue_gather(nx, true);
      issue_idx(it + 2 * P_PD);
      cp_commit();
    }""", """      TK(2);
      issue_gather(nx, true);
      issue_idx(it + 2 * P_PD);
      cp_commit();
      TK(3);
      nst++;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 4) * 12; for (int i = 0; i < 8; i++) d[i] = T[i]; d[11] = nst; }""")
# transposer
rep("""    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(kfull0 + 8 * (it % P_ST), (it / P_ST) & 1);
      if (it >= P_NVT) mbar_wait_cta(vtempty0 + 8 * (it % P_NVT), ((it - P_NVT) / P_NVT) & 1);""", """    unsigned long long T[8] = {0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(kfull0 + 8 * (it % P_ST), (it / P_ST) & 1);
      TK(0);
      if (it >= P_NVT) mbar_wait_cta(vtempty0 + 8 * (it % P_NVT), ((it - P_NVT) / P_NVT) & 1);
      TK(1);""")
rep("""      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % P_NVT)); mbar_arrive(vlfree0 + 8 * (it % P_NVL)); }
    }""", """      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % P_NVT)); mbar_arrive(vlfree0 + 8 * (it % P_NVL)); }
      TK(2);
      nst++;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 4 + 1) * 12; for (int i = 0; i < 8; i++) d[i] = T[i]; d[11] = nst; }""")
# consumers: phases inside step (accumulated over both steps)
rep("""    auto step = [&](float (&sc)[32], float (&sn)[32], uint32_t (&pa)[2][4], int it) {
      if (it + 1 < ntiles) mbar_wait_cta(kfull0 + 8 * ((it + 1) % P_ST), ((it + 1) / P_ST) & 1);
      issue_qk(sn, it + 1);
      wg_commit();
      fence_f(sc);""", """    unsigned long long T[8] = {0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();
    auto step = [&](float (&sc)[32], float (&sn)[32], uint32_t (&pa)[2][4], int it) {
      if (it + 1 < ntiles) mbar_wait_cta(kfull0 + 8 * ((it + 1) % P_ST), ((it + 1) / P_ST) & 1);
      TK(0);
      issue_qk(sn, it + 1);
      wg_commit();
      fence_f(sc);
      TK(1);""")
rep("""      #pragma unroll
      for (int i = 0; i < 32; i++) sc[i] = ex2(fmaf(sc[i], cs, (i & 2) ? nm[1] : nm[0]));""", """      fence_f(sc); TK(2);
      #pragma unroll
      for (int i = 0; i < 32; i++) sc[i] = ex2(fmaf(sc[i], cs, (i & 2) ? nm[1] : nm[0]));""")
rep("""      wg_wait0();   // P.V(it - 1) (O free, its V^T slot refillable) and Q.K^T(it + 1) (K slot refillable) done""", """      fence_u4(pa[0]); fence_u4(pa[1]); TK(3);
      wg_wait0();   // P.V(it - 1) (O free, its V^T slot refillable) and Q.K^T(it + 1) (K slot refillable) done""")
rep("""      mbar_wait_cta(vtfull0 + 8 * (it % P_NVT), (it / P_NVT) & 1);
      const uint64_t dv""", """      TK(4);
      mbar_wait_cta(vtfull0 + 8 * (it % P_NVT), (it / P_NVT) & 1);
      TK(5);
      const uint64_t dv""")
rep("""      wg_commit();   // P.V(it) runs during the next softmax
    };""", """      wg_commit();   // P.V(it) runs during the next softmax
      TK(6);
      nst++;
    };""")
rep("""    wg_wait0();
    fence_f(o);
    fence_u4(pA[0]);""", """    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 4 + 2 + hh) * 12; for (int i = 0; i < 8; i++) d[i] = T[i]; d[11] = nst; }
    wg_wait0();
    fence_f(o);
    fence_u4(pA[0]);""")
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 48, dtype=torch.int64, device='cuda')", 1)
open(sys.argv[2], "w").write(s)
