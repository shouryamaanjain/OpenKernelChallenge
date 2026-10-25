# clock64 phase accumulators in the FP8-V^T producer loop (v41/v42 layout).
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_lpp"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long clk() { unsigned long long t; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t) :: \"memory\"); return t; }\nDEVI int cluster_rank()", 1)
K8 = s.index("attn8_kernel(Params p, int chunk) {")
def rep(old, new):
    global s
    i = s.index(old, K8)
    s = s[:i] + new + s[i + len(old):]
rep("""    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<PD8 - 1>();   // this thread's chunks of tile it landed, and its page-table entries of tile it + PD8
      named_bar(1, 128);    // ... everyone's (the transpose reads chunks other threads copied)""", """    unsigned long long tw = 0, tb = 0, te = 0, tt = 0, ti = 0;
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      const unsigned long long c0 = clk();
      cp_wait<PD8 - 1>();   // this thread's chunks of tile it landed, and its page-table entries of tile it + PD8
      const unsigned long long c1 = clk(); tw += c1 - c0;
      named_bar(1, 128);    // ... everyone's (the transpose reads chunks other threads copied)
      const unsigned long long c2 = clk(); tb += c2 - c1;""")
rep("""      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);
      #pragma unroll
      for (int hh = 0; hh < 2; hh++)""", """      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);
      const unsigned long long c3 = clk(); te += c3 - c2;
      #pragma unroll
      for (int hh = 0; hh < 2; hh++)""")
rep("""      fence_async_smem();   // K and V^T tiles are read by wgmma (async proxy)
      mbar_arrive(full0 + 8 * (it % ST8));
      issue_gather(it + PD8, true);
      issue_idx(it + 2 * PD8);
      cp_commit();""", """      fence_async_smem();   // K and V^T tiles are read by wgmma (async proxy)
      mbar_arrive(full0 + 8 * (it % ST8));
      const unsigned long long c4 = clk(); tt += c4 - c3;
      issue_gather(it + PD8, true);
      issue_idx(it + 2 * PD8);
      cp_commit();
      ti += clk() - c4;""")
rep("""    cp_wait<0>();
  } else {""", """    cp_wait<0>();
    if (wtid == 0) { unsigned long long* d = p.dbg + (blockIdx.y * gridDim.x + blockIdx.x) * 16; d[0] = tw; d[1] = tb; d[2] = te; d[3] = tt; d[4] = ti; d[5] = ntiles; }
  } else {""")
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 16, dtype=torch.int64, device='cuda')", 1)
open(sys.argv[2], "w").write(s)
