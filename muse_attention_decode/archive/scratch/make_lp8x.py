# clock64 phases of attn8x: gatherer (wtid 0 of WG0), P.V warpgroup (wtid 0 of WG1), softmax (wtid 0 of WG2/3)
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'load_inline\("([A-Za-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_lp8x"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long clk() { unsigned long long t; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t) :: \"memory\"); return t; }\n#define TK(i) { const unsigned long long cc = clk(); T[i] += cc - cprev; cprev = cc; }\nDEVI int cluster_rank()", 1)
K8 = s.index("attn8x_kernel(Params p, int chunk) {")
def rep(old, new):
    global s
    i = s.index(old, K8)
    s = s[:i] + new + s[i + len(old):]
rep("""    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<X_PD - 1>();
      fence_async_smem();
      named_bar(1, 128);""", """    unsigned long long T[8] = {0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<X_PD - 1>();
      TK(0);
      fence_async_smem();
      named_bar(1, 128);
      TK(1);""")
rep("""      issue_gather(nx, true);
      issue_idx(it + 2 * X_PD);
      cp_commit();
    }""", """      TK(2);
      issue_gather(nx, true);
      issue_idx(it + 2 * X_PD);
      cp_commit();
      TK(3);
      nst++;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 4) * 12; for (int i = 0; i < 8; i++) d[i] = T[i]; d[11] = nst; }""")
# P.V warpgroup
rep("""    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(kfull0 + 8 * (it % X_ST), (it / X_ST) & 1);   // V landing of tile it complete""", """    unsigned long long T[8] = {0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(kfull0 + 8 * (it % X_ST), (it / X_ST) & 1);   // V landing of tile it complete
      TK(0);""")
rep("""      named_bar(3, 128);    // the whole V^T tile written
      const int slot = it % X_NX;
      mbar_wait_cta(xfull0 + 8 * slot, (it / X_NX) & 1);   // both heads' P (and rescale factors) stored""", """      TK(1);
      named_bar(3, 128);    // the whole V^T tile written
      TK(2);
      const int slot = it % X_NX;
      mbar_wait_cta(xfull0 + 8 * slot, (it / X_NX) & 1);   // both heads' P (and rescale factors) stored
      TK(3);""")
rep("""      wg_commit();
      wg_wait0();
      fence_f(oa);
      fence_f(ob);
      if (lane == 0) mbar_arrive(xempty0 + 8 * slot);   // P slot and V^T slot free
    }""", """      wg_commit();
      TK(4);
      wg_wait0();
      fence_f(oa);
      fence_f(ob);
      TK(5);
      if (lane == 0) mbar_arrive(xempty0 + 8 * slot);   // P slot and V^T slot free
      nst++;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 4 + 1) * 12; for (int i = 0; i < 8; i++) d[i] = T[i]; d[11] = nst; }""")
# softmax
rep("""    auto step = [&](float (&sc)[32], float (&sn)[32], int it) {
      if (it + 1 < ntiles) mbar_wait_cta(kfull0 + 8 * ((it + 1) % X_ST), ((it + 1) / X_ST) & 1);
      issue_qk(sn, it + 1);
      wg_commit();
      fence_f(sc);""", """    unsigned long long T[8] = {0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();
    auto step = [&](float (&sc)[32], float (&sn)[32], int it) {
      if (it + 1 < ntiles) mbar_wait_cta(kfull0 + 8 * ((it + 1) % X_ST), ((it + 1) / X_ST) & 1);
      TK(0);
      issue_qk(sn, it + 1);
      wg_commit();
      fence_f(sc);
      TK(1);""")
rep("""      const int slot = it % X_NX;
      if (it >= X_NX) mbar_wait_cta(xempty0 + 8 * slot, ((it - X_NX) / X_NX) & 1);   // warpgroup 1 done with the slot""", """      fence_u4(pa[0]); fence_u4(pa[1]); TK(2);
      const int slot = it % X_NX;
      if (it >= X_NX) mbar_wait_cta(xempty0 + 8 * slot, ((it - X_NX) / X_NX) & 1);   // warpgroup 1 done with the slot
      TK(3);""")
rep("""      wg_wait0();           // Q.K^T(it + 1) done (it had the whole softmax to run)
      fence_f(sn);
      if (it + 1 < ntiles && lane == 0) mbar_arrive(kempty0 + 8 * ((it + 1) % X_ST));
    };""", """      TK(4);
      wg_wait0();           // Q.K^T(it + 1) done (it had the whole softmax to run)
      fence_f(sn);
      TK(5);
      if (it + 1 < ntiles && lane == 0) mbar_arrive(kempty0 + 8 * ((it + 1) % X_ST));
      nst++;
    };""")
rep("""    if (t == 0) {
      mfin[hh * 64 + 16 * warp + g] = m[0];""", """    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 4 + 2 + hh) * 12; for (int i = 0; i < 8; i++) d[i] = T[i]; d[11] = nst; }
    if (t == 0) {
      mfin[hh * 64 + 16 * warp + g] = m[0];""")
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 48, dtype=torch.int64, device='cuda')", 1)
open(sys.argv[2], "w").write(s)
