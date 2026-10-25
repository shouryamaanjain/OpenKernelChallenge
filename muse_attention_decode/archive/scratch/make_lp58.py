# clock64 phases of the v58 L=8 pipelined consumer step and the producer loop.
import re, sys
s = open(sys.argv[1]).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_lp"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long clk() { unsigned long long t; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t) :: \"memory\"); return t; }\n#define TK(i) { const unsigned long long cc = clk(); T[i] += cc - cprev; cprev = cc; }\nDEVI int cluster_rank()", 1)
K8 = s.index("attn8_kernel(Params p, int chunk) {")
def rep(old, new):
    global s
    i = s.index(old, K8)
    s = s[:i] + new + s[i + len(old):]
# consumer timers
rep("    float m[2] = {-INFINITY, -INFINITY};\n", "    float m[2] = {-INFINITY, -INFINITY};\n    unsigned long long T[10] = {0,0,0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();\n")
rep("""      issue_pv(it, pcur);
      issue_qk(it + 2, sfree);
      wg_commit();
      float alpha[2] = {1.f, 1.f};""", """      TK(0);
      issue_pv(it, pcur);
      TK(1);
      issue_qk(it + 2, sfree);
      wg_commit();
      TK(2);
      float alpha[2] = {1.f, 1.f};""")
rep("""      wg_wait0();
      fence_f(o);
      fence_f(sfree);
      fence_u4(pcur[0]);
      fence_u4(pcur[1]);
      if (wtid == 0 && it < ntiles) mbar_arrive(empty0 + 8 * (it % ST8));""", """      fence_u4(pnext[0]); fence_u4(pnext[1]);
      TK(3);
      wg_wait0();
      fence_f(o);
      fence_f(sfree);
      fence_u4(pcur[0]);
      fence_u4(pcur[1]);
      TK(4);
      if (wtid == 0 && it < ntiles) mbar_arrive(empty0 + 8 * (it % ST8));""")
rep("""          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
    };
    if (PIPE) {""", """          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
      fence_f(o);
      TK(5);
      nst++;
    };
    if (PIPE) {""")
rep("""    // ---- 4c. push partial rows""", """    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 3 + h + 1) * 12; for (int i = 0; i < 9; i++) d[i] = T[i]; d[11] = nst; }
    // ---- 4c. push partial rows""")
# producer timers
rep("""    int vls = 0;   // it % NVL
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<PD8 - 1>();   // this thread's chunks of tile it landed, and its page-table entries of tile it + PD8
      named_bar(1, 128);    // ... everyone's (the transpose reads chunks other threads copied)""", """    int vls = 0;   // it % NVL
    unsigned long long T[10] = {0,0,0,0,0,0,0,0,0,0}; unsigned long long nst = 0, cprev = clk();
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<PD8 - 1>();   // this thread's chunks of tile it landed, and its page-table entries of tile it + PD8
      TK(0);
      named_bar(1, 128);    // ... everyone's (the transpose reads chunks other threads copied)
      TK(1);""")
rep("""      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);
      #pragma unroll
      for (int hh = 0; hh < 2; hh++)""", """      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);
      TK(2);
      #pragma unroll
      for (int hh = 0; hh < 2; hh++)""")
rep("""      fence_async_smem();   // K and V^T tiles are read by wgmma (async proxy)
      mbar_arrive(full0 + 8 * (it % ST8));
      issue_gather(it + PD8, true);
      issue_idx(it + 2 * PD8);
      cp_commit();
      if (++vls == NVL) vls = 0;
    }""", """      fence_async_smem();   // K and V^T tiles are read by wgmma (async proxy)
      TK(3);
      mbar_arrive(full0 + 8 * (it % ST8));
      issue_gather(it + PD8, true);
      issue_idx(it + 2 * PD8);
      cp_commit();
      TK(4);
      if (++vls == NVL) vls = 0;
      nst++;
    }
    if (wtid == 0) { unsigned long long* d = p.dbg + ((blockIdx.y * gridDim.x + blockIdx.x) * 3) * 12; for (int i = 0; i < 9; i++) d[i] = T[i]; d[11] = nst; }""")
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 36, dtype=torch.int64, device='cuda')", 1)
open(sys.argv[2], "w").write(s)
