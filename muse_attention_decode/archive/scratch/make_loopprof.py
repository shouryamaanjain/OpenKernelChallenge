# Instrument the q_len-8 kernel's producer/consumer loops with clock64 phase accumulators.
# usage: python make_loopprof.py <sub.py> <out.py>
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_lp"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long clk() { unsigned long long t; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t)); return t; }\nDEVI int cluster_rank()", 1)
def rep(old, new):
    global s
    assert old in s, old[:80]
    s = s.replace(old, new, 1)
rep("""    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<ST8 - 2>();   // tile it landed (this thread's copies)""", """    unsigned long long tw = 0, te = 0, ti = 0;
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      unsigned long long c0 = clk();
      cp_wait<ST8 - 2>();   // tile it landed (this thread's copies)""")
rep("""      mbar_arrive(full0 + 8 * (it % ST8));
      named_bar(1, 128);    // page-table entries loaded by other producer threads are visible""", """      mbar_arrive(full0 + 8 * (it % ST8));
      named_bar(1, 128);    // page-table entries loaded by other producer threads are visible
      unsigned long long c1 = clk(); tw += c1 - c0;""")
rep("""      if (it >= 1 && it + ST8 - 1 < ntiles) mbar_wait_cta(empty0 + 8 * ((it - 1) % ST8), ((it - 1) / ST8) & 1);
      issue_gather(it + ST8 - 1);
      issue_idx(it + 2 * ST8 - 1);
      cp_commit();
    }
    cp_wait<0>();""", """      if (it >= 1 && it + ST8 - 1 < ntiles) mbar_wait_cta(empty0 + 8 * ((it - 1) % ST8), ((it - 1) / ST8) & 1);
      unsigned long long c2 = clk(); te += c2 - c1;
      issue_gather(it + ST8 - 1);
      issue_idx(it + 2 * ST8 - 1);
      cp_commit();
      ti += clk() - c2;
    }
    cp_wait<0>();
    if (wtid == 0) { unsigned long long* d = p.dbg + (blockIdx.y * gridDim.x + blockIdx.x) * 16; d[0] = tw; d[1] = te; d[2] = ti; d[3] = ntiles; }""")
rep("""    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(full0 + 8 * (it % ST8), (it / ST8) & 1);""", """    unsigned long long cw = 0, cq = 0, cqw = 0, csm = 0, cpv = 0;
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      unsigned long long c0 = clk();
      mbar_wait_cta(full0 + 8 * (it % ST8), (it / ST8) & 1);
      unsigned long long c1 = clk(); cw += c1 - c0;""")
rep("""      if (h == 0) transpose_v();
      wg_wait0();""", """      if (h == 0) transpose_v();
      unsigned long long c2 = clk(); cq += c2 - c1;
      wg_wait0();
      unsigned long long c3 = clk(); cqw += c3 - c2;""")
rep("""      if (h == 1) transpose_v();
      wg_fence();""", """      unsigned long long c4 = clk(); csm += c4 - c3;
      if (h == 1) transpose_v();
      wg_fence();""")
rep("""      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
    }""", """      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
      cpv += clk() - c4;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + (blockIdx.y * gridDim.x + blockIdx.x) * 16 + 4 + 5 * h; d[0] = cw; d[1] = cq; d[2] = cqw; d[3] = csm; d[4] = cpv; }""")
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])\n    return out', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)\n    return out')
s = s.replace("_mod = None\n_bufs = {}", "_mod = None\n_bufs = {}\nDBG = torch.zeros(4096 * 16, dtype=torch.int64, device='cuda')")
open(sys.argv[2], "w").write(s)
