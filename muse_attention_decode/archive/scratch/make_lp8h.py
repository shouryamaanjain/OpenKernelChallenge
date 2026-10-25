# clock64 phases of attn8h: producer loop (thread 0) and consumer loops (wtid 0 of each consumer WG)
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_lp8h"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long clk() { unsigned long long t; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t) :: \"memory\"); return t; }\n#define TK(i) { const unsigned long long cc = clk(); T[i] += cc - cprev; cprev = cc; }\nDEVI int cluster_rank()", 1)
K8 = s.index("__global__ void __launch_bounds__(H_NT, OCC) attn8h_kernel(Params p, int chunk) {")
def rep(old, new):
    global s
    i = s.index(old, K8)
    s = s[:i] + new + s[i + len(old):]
# producer
rep("""    int vls = 0;
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<H_PD - 1>();
      fence_async_smem();
      named_bar(1, 128);""", """    int vls = 0;
    unsigned long long T[8] = {0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<H_PD - 1>();
      TK(0);
      fence_async_smem();
      named_bar(1, 128);
      TK(1);""")
rep("""      if (it >= H_NVT) mbar_wait_cta(empty0 + 8 * ((it - H_NVT) % H_ST), ((it - H_NVT) / H_ST) & 1);
      const uint32_t sV = vland_u + vls * H_KT, sVt = vt_u + (it % H_NVT) * H_VT;""", """      if (it >= H_NVT) mbar_wait_cta(empty0 + 8 * ((it - H_NVT) % H_ST), ((it - H_NVT) / H_ST) & 1);
      TK(2);
      const uint32_t sV = vland_u + vls * H_KT, sVt = vt_u + (it % H_NVT) * H_VT;""")
rep("""      fence_async_smem();
      __syncwarp();
      if (lane == 0) mbar_arrive(vtfull0 + 8 * (it % H_NVT));
      issue_gather(it + H_PD, true);
      issue_idx(it + 2 * H_PD);
      cp_commit();
      if (++vls == H_NVL) vls = 0;
    }""", """      fence_async_smem();
      TK(3);
      __syncwarp();
      if (lane == 0) mbar_arrive(vtfull0 + 8 * (it % H_NVT));
      issue_gather(it + H_PD, true);
      issue_idx(it + 2 * H_PD);
      cp_commit();
      TK(4);
      if (++vls == H_NVL) vls = 0;
      nst++;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 3) * 12; for (int i = 0; i < 8; i++) d[i] = T[i]; d[11] = nst; }""")
# consumer
rep("""    issue_qk(cw);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = cw; it < ntiles; it += 2) {
      fence_f(sa);""", """    issue_qk(cw);
    wg_commit();
    wg_wait0();
    unsigned long long T[8] = {0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();
    #pragma unroll 1
    for (int it = cw; it < ntiles; it += 2) {
      fence_f(sa);
      TK(0);""")
rep("""      issue_pv(it);
      issue_qk(it + 2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_f(sa);
      fence_u4(pa[0]); fence_u4(pa[1]);
      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % H_ST));
    }""", """      fence_u4(pa[0]); fence_u4(pa[1]); fence_f(o);
      TK(1);
      issue_pv(it);
      TK(2);
      issue_qk(it + 2);
      wg_commit();
      TK(3);
      wg_wait0();
      fence_f(o);
      fence_f(sa);
      fence_u4(pa[0]); fence_u4(pa[1]);
      TK(4);
      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % H_ST));
      nst++;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 3 + 1 + cw) * 12; for (int i = 0; i < 8; i++) d[i] = T[i]; d[11] = nst; }""")
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 36, dtype=torch.int64, device='cuda')", 1)
open(sys.argv[2], "w").write(s)
