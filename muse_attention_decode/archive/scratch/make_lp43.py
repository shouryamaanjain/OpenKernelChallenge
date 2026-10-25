# clock64 phase accumulators inside the pipelined consumer step of v43-style kernels.
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_lp"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long clk() { unsigned long long t; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t) :: \"memory\"); return t; }\nDEVI int cluster_rank()", 1)
K8 = s.index("template <bool PIPE>\n__global__ void __launch_bounds__(NT8, 1) attn8_kernel")
def rep(old, new):
    global s
    i = s.index(old, K8)
    s = s[:i] + new + s[i + len(old):]
rep("    float sa[32], sb[32];\n", "    float sa[32], sb[32];\n    unsigned long long tA = 0, tB = 0, tC = 0, tD = 0, tE = 0, nst = 0, cA;\n")
rep("""    auto step = [&](int it, float (&snext)[32], float (&sfree)[32], uint32_t (&pcur)[2][4], uint32_t (&pnext)[2][4]) {
      issue_pv(it, pcur);
      issue_qk(it + 2, sfree);
      wg_commit();""", """    auto step = [&](int it, float (&snext)[32], float (&sfree)[32], uint32_t (&pcur)[2][4], uint32_t (&pnext)[2][4]) {
      const unsigned long long c0 = clk();
      issue_pv(it, pcur);
      issue_qk(it + 2, sfree);
      wg_commit();
      const unsigned long long c1 = clk(); tA += c1 - c0; cA = c1;""")
rep("""      wg_wait0();
      fence_f(o);
      fence_f(sfree);
      fence_u4(pcur[0]);
      fence_u4(pcur[1]);
      if (wtid == 0 && it < ntiles) mbar_arrive(empty0 + 8 * (it % ST8));""", """      const unsigned long long c4 = clk(); tD += c4 - cA;
      wg_wait0();
      fence_f(o);
      fence_f(sfree);
      fence_u4(pcur[0]);
      fence_u4(pcur[1]);
      if (wtid == 0 && it < ntiles) mbar_arrive(empty0 + 8 * (it % ST8));
      const unsigned long long c5 = clk(); tE += c5 - c4; nst++;""")
# inside softmax: time the exp block (incl. ping-pong barrier) separately: accumulate into tB (max) and tC (exp)
rep("""      float e[32];
      named_bar(3 + h, 256);""", """      const unsigned long long cs0 = clk();
      float e[32];
      named_bar(3 + h, 256);""")
rep("""      named_arrive(4 - h, 256);    // hand the MUFU to the other warpgroup""", """      named_arrive(4 - h, 256);    // hand the MUFU to the other warpgroup
      tC += clk() - cs0;""")
i = s.index("    // ---- 4c. push partial rows", K8)
s = s[:i] + "    if (wtid == 0) { unsigned long long* d = p.dbg + (blockIdx.y * gridDim.x + blockIdx.x) * 16 + 8 * h; d[0] = tA; d[1] = tC; d[2] = tD; d[3] = tE; d[4] = nst; }\n" + s[i:]
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 16, dtype=torch.int64, device='cuda')", 1)
open(sys.argv[2], "w").write(s)
