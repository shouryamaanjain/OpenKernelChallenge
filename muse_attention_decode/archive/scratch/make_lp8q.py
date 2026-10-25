# clock64 phases of attn8q: gatherer loop (wtid 0 of WG0) and consumer loops (wtid 0 of each consumer WG)
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_lp8q"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long clk() { unsigned long long t; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t) :: \"memory\"); return t; }\n#define TK(i) { const unsigned long long cc = clk(); T[i] += cc - cprev; cprev = cc; }\nDEVI int cluster_rank()", 1)
K8 = s.index("attn8q_kernel(Params p, int chunk) {")
def rep(old, new):
    global s
    i = s.index(old, K8)
    s = s[:i] + new + s[i + len(old):]
rep("""    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<Q_PD - 1>();
      fence_async_smem();
      named_bar(1, 128);
      if (wtid == 0) mbar_arrive(full0 + 8 * (it % Q_ST));
      const int nx = it + Q_PD;""", """    unsigned long long T[8] = {0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<Q_PD - 1>();
      TK(0);
      fence_async_smem();
      named_bar(1, 128);
      TK(1);
      if (wtid == 0) mbar_arrive(full0 + 8 * (it % Q_ST));
      const int nx = it + Q_PD;""")
rep("""      issue_idx(it + 2 * Q_PD);
      cp_commit();
    }""", """      TK(2);
      issue_idx(it + 2 * Q_PD);
      cp_commit();
      TK(3);
      nst++;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 5) * 12; for (int i = 0; i < 8; i++) d[i] = T[i]; d[11] = nst; }""")
rep("""    #pragma unroll 1
    for (int it = pr; it < ntiles; it += 2) {
      fence_f(sa);""", """    unsigned long long T[8] = {0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();
    #pragma unroll 1
    for (int it = pr; it < ntiles; it += 2) {
      fence_f(sa);
      TK(0);""")
rep("""      #pragma unroll
      for (int i = 0; i < 32; i++) sa[i] = ex2(fmaf(sa[i], cs, (i & 2) ? nm[1] : nm[0]));""", """      fence_f(sa); TK(1);
      #pragma unroll
      for (int i = 0; i < 32; i++) sa[i] = ex2(fmaf(sa[i], cs, (i & 2) ? nm[1] : nm[0]));""")
rep("""      // V tile of this head -> this consumer's V^T buffer (the previous P.V finished at the last wait)""", """      fence_u4(pa[0]); fence_u4(pa[1]); TK(2);
      // V tile of this head -> this consumer's V^T buffer (the previous P.V finished at the last wait)""")
rep("""      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % Q_ST));   // K (Q.K^T done) and V landing (transposed) free""", """      TK(3);
      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % Q_ST));   // K (Q.K^T done) and V landing (transposed) free""")
rep("""      wgmma_n72(o, pa[1], dv + 2);
      issue_qk(it + 2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_f(sa);
      fence_u4(pa[0]); fence_u4(pa[1]);
    }""", """      wgmma_n72(o, pa[1], dv + 2);
      TK(4);
      if (it + 2 < ntiles) mbar_wait_cta(full0 + 8 * ((it + 2) % Q_ST), ((it + 2) / Q_ST) & 1);
      TK(5);
      issue_qk(it + 2);
      wg_commit();
      TK(6);
      wg_wait0();
      fence_f(o);
      fence_f(sa);
      fence_u4(pa[0]); fence_u4(pa[1]);
      TK(7);
      nst++;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 5 + 1 + k) * 12; for (int i = 0; i < 8; i++) d[i] = T[i]; d[11] = nst; }""")
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 60, dtype=torch.int64, device='cuda')", 1)
open(sys.argv[2], "w").write(s)
