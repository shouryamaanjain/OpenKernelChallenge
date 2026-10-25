# clock64 phase accumulators for the f16-PV q_len-8 kernel (v27 layout).
# usage: python make_loopprof27.py <sub.py> <out.py>
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_lp"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long clk() { unsigned long long t; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t) :: \"memory\"); return t; }\nDEVI int cluster_rank()", 1)
def rep(old, new):
    global s
    assert old in s, old[:100]
    s = s.replace(old, new, 1)
rep("""    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<ST8 - 2>();   // tile it landed (this thread's copies)
      named_bar(1, 128);    // ... and everyone else's (V rows, page-table entries)""", """    unsigned long long tw = 0, tf = 0, tc = 0, te = 0, ti = 0;
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      unsigned long long c0 = clk();
      cp_wait<ST8 - 2>();   // tile it landed (this thread's copies)
      named_bar(1, 128);    // ... and everyone else's (V rows, page-table entries)
      unsigned long long c1 = clk(); tw += c1 - c0;""")
rep("""      if (it >= NV16) mbar_wait_cta(empty0 + 8 * ((it - NV16) % ST8), ((it - NV16) / ST8) & 1);  // f16 slot free
""", """      if (it >= NV16) mbar_wait_cta(empty0 + 8 * ((it - NV16) % ST8), ((it - NV16) / ST8) & 1);  // f16 slot free
      unsigned long long c2 = clk(); tf += c2 - c1;
""")
rep("""      mbar_arrive(full0 + 8 * (it % ST8));
      // tile it+ST8-1 reuses the slot of tile it-1: wait until both consumers released it
      if (it >= 1 && it + ST8 - 1 < ntiles) mbar_wait_cta(empty0 + 8 * ((it - 1) % ST8), ((it - 1) / ST8) & 1);
      issue_gather(it + ST8 - 1);
      issue_idx(it + 2 * ST8 - 1);
      cp_commit();
    }
    cp_wait<0>();""", """      mbar_arrive(full0 + 8 * (it % ST8));
      unsigned long long c3 = clk(); tc += c3 - c2;
      // tile it+ST8-1 reuses the slot of tile it-1: wait until both consumers released it
      if (it >= 1 && it + ST8 - 1 < ntiles) mbar_wait_cta(empty0 + 8 * ((it - 1) % ST8), ((it - 1) / ST8) & 1);
      unsigned long long c4 = clk(); te += c4 - c3;
      issue_gather(it + ST8 - 1);
      issue_idx(it + 2 * ST8 - 1);
      cp_commit();
      ti += clk() - c4;
    }
    cp_wait<0>();
    if (wtid == 0) { unsigned long long* d = p.dbg + (blockIdx.y * gridDim.x + blockIdx.x) * 16; d[0] = tw; d[1] = tf; d[2] = tc; d[3] = te; d[4] = ti; d[5] = ntiles; }""")
rep("""    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(full0 + 8 * (it % ST8), (it / ST8) & 1);""", """    unsigned long long cw = 0, cq = 0, cm = 0, ce = 0, cp = 0;
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      unsigned long long k0 = clk();
      mbar_wait_cta(full0 + 8 * (it % ST8), (it / ST8) & 1);
      unsigned long long k1 = clk(); cw += k1 - k0;""")
rep("""      fence_f(sacc);
      const int pos0 = p0 + it * TILE;""", """      fence_f(sacc);
      unsigned long long k2 = clk(); cq += k2 - k1;
      const int pos0 = p0 + it * TILE;""")
rep("""      const float nm0 = (m[0] == -INFINITY) ? 0.f : OFFSET - m[0];""", """      unsigned long long k3 = clk(); cm += k3 - k2;
      const float nm0 = (m[0] == -INFINITY) ? 0.f : OFFSET - m[0];""")
rep("""      fence_f(o);
      wg_fence();
      const uint32_t vb""", """      unsigned long long k4 = clk(); ce += k4 - k3;
      fence_f(o);
      wg_fence();
      const uint32_t vb""")
rep("""      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
    }""", """      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
      cp += clk() - k4;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + (blockIdx.y * gridDim.x + blockIdx.x) * 16 + 6 + 5 * h; d[0] = cw; d[1] = cq; d[2] = cm; d[3] = ce; d[4] = cp; }""")
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
rep('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
rep("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(4096 * 16, dtype=torch.int64, device='cuda')")
open(sys.argv[2], "w").write(s)
