# clock64 phases of the v60 consumer loop (per consumer warpgroup, thread wtid 0).
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_lpw"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long clk() { unsigned long long t; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t) :: \"memory\"); return t; }\n#define TK(i) { const unsigned long long cc = clk(); T[i] += cc - cprev; cprev = cc; }\nDEVI int cluster_rank()", 1)
K8 = s.index("attn8w_kernel(Params p, int chunk) {")
def rep(old, new):
    global s
    i = s.index(old, K8)
    s = s[:i] + new + s[i + len(old):]
rep("""    issue_qk(cw);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = cw; it < ntiles; it += 2) {""", """    issue_qk(cw);
    wg_commit();
    wg_wait0();
    unsigned long long T[8] = {0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();
    #pragma unroll 1
    for (int it = cw; it < ntiles; it += 2) {""")
rep("""      float mx[4];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {""", """      TK(0);
      float mx[4];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {""")
rep("""      float ea[32], eb[32];""", """      fence_f(sa); fence_f(sb);
      TK(1);
      float ea[32], eb[32];""")
rep("""      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f || alpha[2] != 1.f || alpha[3] != 1.f)) {""", """      fence_u4(pa[0]); fence_u4(pa[1]); fence_u4(pb[0]); fence_u4(pb[1]);
      TK(2);
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f || alpha[2] != 1.f || alpha[3] != 1.f)) {""")
rep("""      issue_pv(it);
      issue_qk(it + 2);
      wg_commit();
      wg_wait0();""", """      fence_f(oa); fence_f(ob);
      TK(3);
      issue_pv(it);
      TK(4);
      issue_qk(it + 2);
      wg_commit();
      TK(5);
      wg_wait0();
      fence_f(oa); fence_f(ob);
      TK(6);""")
rep("""      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
    }""", """      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
      nst++;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 2 + cw) * 12; for (int i = 0; i < 8; i++) d[i] = T[i]; d[11] = nst; }""")
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 24, dtype=torch.int64, device='cuda')", 1)
open(sys.argv[2], "w").write(s)
