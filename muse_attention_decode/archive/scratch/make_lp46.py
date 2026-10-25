# Fine-grained clock64 phases of the v46 wide consumer step.
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_lp"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long clk() { unsigned long long t; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t) :: \"memory\"); return t; }\nDEVI int cluster_rank()", 1)
K8 = s.index("attn8_kernel(Params p, int chunk) {")
def rep(old, new):
    global s
    i = s.index(old, K8)
    s = s[:i] + new + s[i + len(old):]
rep("    float sw[64];\n", "    float sw[64];\n    unsigned long long T[10] = {0,0,0,0,0,0,0,0,0,0}; unsigned long long nst = 0;\n#define TK(i) { const unsigned long long cc = clk(); T[i] += cc - cprev; cprev = cc; }\n")
rep("""      const bool has1 = t0 + 1 < ntiles;
      mbar_wait_cta(full0 + 8 * (t0 % ST8), (t0 / ST8) & 1);
      if (has1) mbar_wait_cta(full0 + 8 * ((t0 + 1) % ST8), ((t0 + 1) / ST8) & 1);""", """      unsigned long long cprev = clk();
      const bool has1 = t0 + 1 < ntiles;
      mbar_wait_cta(full0 + 8 * (t0 % ST8), (t0 / ST8) & 1);
      if (has1) mbar_wait_cta(full0 + 8 * ((t0 + 1) % ST8), ((t0 + 1) / ST8) & 1);
      TK(0);""")
rep("""        wgmma_ss_n128(sw, dq + 2, dk + 2, 1);
        wg_commit();
        wg_wait0();
        fence_f(sw);
      }""", """        wgmma_ss_n128(sw, dq + 2, dk + 2, 1);
        wg_commit();
        TK(1);
        wg_wait0();
        fence_f(sw);
        TK(2);
      }""")
rep("""      float alpha[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mx0 = fmaxf(sw[2 * hf], sw[2 * hf + 1]), mx1""", """      TK(3);
      float alpha[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mx0 = fmaxf(sw[2 * hf], sw[2 * hf + 1]), mx1""")
rep("""      named_bar(3 + h, 256);       // the other warpgroup finished its exponentials
      #pragma unroll
      for (int i = 0; i < 64; i++) sw[i] = ex2(fmaf(sw[i], cs, (i & 2) ? nm1 : nm0));
      named_arrive(4 - h, 256);    // hand the MUFU to the other warpgroup""", """      TK(4);
      named_bar(3 + h, 256);       // the other warpgroup finished its exponentials
      TK(5);
      #pragma unroll
      for (int i = 0; i < 64; i++) sw[i] = ex2(fmaf(sw[i], cs, (i & 2) ? nm1 : nm0));
      fence_f(sw);
      TK(6);
      named_arrive(4 - h, 256);    // hand the MUFU to the other warpgroup""")
rep("""        wgmma_n72(o, pw[3], dv1 + 2);
        wg_commit();
        wg_wait0();""", """        wgmma_n72(o, pw[3], dv1 + 2);
        wg_commit();
        TK(7);
        wg_wait0();""")
rep("""      if (wtid == 0) {
        mbar_arrive(empty0 + 8 * (t0 % ST8));
        if (has1) mbar_arrive(empty0 + 8 * ((t0 + 1) % ST8));
      }
    }""", """      TK(8);
      if (wtid == 0) {
        mbar_arrive(empty0 + 8 * (t0 % ST8));
        if (has1) mbar_arrive(empty0 + 8 * ((t0 + 1) % ST8));
      }
      nst++;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 2 + h) * 12; for (int i = 0; i < 9; i++) d[i] = T[i]; d[11] = nst; }""")
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 24, dtype=torch.int64, device='cuda')", 1)
open(sys.argv[2], "w").write(s)
