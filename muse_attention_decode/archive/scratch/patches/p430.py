# p430: attn8q per-request chunking (full attention): chunk_b = ceil((s + L) / (K C)) rounded up to tiles instead of the
# host's max_pages-based chunk (s is needed before the first page-table entry anyway), so the CTAs of a request share
# its actual keys (agentic spread: the busiest CTA has ~3% fewer keys at batch 16). Flag: pt_prefetch bit 42 (template RC).
# Also folds p428/p429's epilogue variants in as E2 = 1 (bit 41) / 2 (bit 43). usage: p430.py SRC DST MODNAME
import sys, re, subprocess
src, dst, mod = sys.argv[1:4]
subprocess.check_call([sys.executable, "/home/ubuntu/okc-work/muse_attention_decode/scratch/patches/p428.py", src, dst + ".tmp", mod])
s = open(dst + ".tmp").read()
def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:120])
    s = s.replace(a, b)
# E2 = 2: stores into per-cluster slots (p429), selected at compile time inside the E2 block
rep("    float* ga0 = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row0) * PSTR;\n",
    "    float* ga0 = E2 == 2 ? p.gpart + ((size_t)(b * p.ngrp + grp) * p.K * ROWS + row0) * PSTR : p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row0) * PSTR;\n    const int kcs = kc;\n")
rep("""      if (act0) {
        red_add_v4(ga0 + 8 * d8, om[0] * sc, om[1] * sc, om[2] * sc, om[3] * sc);
        red_add_v4(ga0 + 8 * d8 + 4, om[4] * sc, om[5] * sc, om[6] * sc, om[7] * sc);
        if (d8 == 0) red_add_f32(ga0 + 64, Lw * sc);
      }""", """      if (act0 && E2 == 2) {   // plain stores into this cluster's slot
        float* gs0 = ga0 + (size_t)kcs * ROWS * PSTR;
        reinterpret_cast<float4*>(gs0 + 8 * d8)[0] = make_float4(om[0] * sc, om[1] * sc, om[2] * sc, om[3] * sc);
        reinterpret_cast<float4*>(gs0 + 8 * d8)[1] = make_float4(om[4] * sc, om[5] * sc, om[6] * sc, om[7] * sc);
        if (d8 == 0) gs0[64] = Lw * sc;
      } else if (act0) {
        red_add_v4(ga0 + 8 * d8, om[0] * sc, om[1] * sc, om[2] * sc, om[3] * sc);
        red_add_v4(ga0 + 8 * d8 + 4, om[4] * sc, om[5] * sc, om[6] * sc, om[7] * sc);
        if (d8 == 0) red_add_f32(ga0 + 64, Lw * sc);
      }""")
rep("""    float o[8], lt = 0.f;
    if (act0) {
      const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga0 + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga0 + 8 * d8 + 4));""",
"""    float o[8], lt = 0.f;
    if (act0 && E2 == 2) {   // the other clusters' slots, then this cluster's rows from registers
      lt = Lw * sc;
      #pragma unroll
      for (int e = 0; e < 8; e++) o[e] = om[e] * sc;
      #pragma unroll 1
      for (int k0 = 0; k0 < p.K; k0 += 4) {
        float4 a0[4], a1[4]; float al[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          const int k = k0 + u;
          const bool use = k < p.K && k != kcs;
          const float* gk = ga0 + (size_t)(use ? k : 0) * ROWS * PSTR;
          a0[u] = use ? __ldcg(reinterpret_cast<const float4*>(gk + 8 * d8)) : make_float4(0.f, 0.f, 0.f, 0.f);
          a1[u] = use ? __ldcg(reinterpret_cast<const float4*>(gk + 8 * d8 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
          al[u] = use ? __ldcg(gk + 64) : 0.f;
        }
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          o[0] += a0[u].x; o[1] += a0[u].y; o[2] += a0[u].z; o[3] += a0[u].w;
          o[4] += a1[u].x; o[5] += a1[u].y; o[6] += a1[u].z; o[7] += a1[u].w; lt += al[u];
        }
      }
    } else if (act0) {
      const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga0 + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga0 + 8 * d8 + 4));""")
# per-request chunking (RC)
rep("template <int CREG, int CC = 0, int E2 = 0>   // consumer registers after setmaxnreg (gatherers drop to 40); CC: compile-time cluster size; E2: epilogue 2\n",
    "template <int CREG, int CC = 0, int E2 = 0, int RC = 0>   // consumer registers after setmaxnreg (gatherers drop to 40); CC: compile-time cluster size; E2: epilogue 2; RC: per-request chunks\n")
k0 = s.index("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
a = "  if (p.window == 0) {\n    p0 = q * chunk;\n    ntiles = (chunk + TILE - 1) / TILE;\n  } else {"
k1 = s.index(a, k0)
s = s[:k1] + "  if (RC && p.window == 0) chunk = ((s + L + nparts - 1) / nparts + TILE - 1) / TILE * TILE;   // this request's own keys\n" + s[k1:]
# host selection
rep("      auto kq = ((pt_prefetch >> 41) & 1) ? ((pt_prefetch & 131072) ? attn8q_kernel<112, 0, 1> : attn8q_kernel<104, 0, 1>)\n"
    "                                          : ((pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>);   // (a compile-time C = 2 instance runs slower)\n",
    "      const int e2 = ((pt_prefetch >> 41) & 1) ? 1 : ((pt_prefetch >> 43) & 1) ? 2 : 0, rc = (int)((pt_prefetch >> 42) & 1);\n"
    "      auto kq = rc ? (e2 == 1 ? attn8q_kernel<104, 0, 1, 1> : e2 == 2 ? attn8q_kernel<104, 0, 2, 1> : attn8q_kernel<104, 0, 0, 1>)\n"
    "                   : (e2 == 1 ? attn8q_kernel<104, 0, 1> : e2 == 2 ? attn8q_kernel<104, 0, 2> : ((pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>));   // (a compile-time C = 2 instance runs slower)\n")
rep("Q_E2 = True              # attn8q epilogue 2 (one-pass merge, ticket, last cluster adds its rows locally)\n",
    "Q_E2 = 0                 # attn8q epilogue: 0 = cluster merge + red.add + last cluster; 1 = one-pass merge + ticket, the last cluster adds\n"
    "                         # its rows locally (red.add); 2 = the same with per-cluster slots (plain stores)\n"
    "Q_RC = True              # attn8q full attention: per-request chunks from the actual length (not max_pages)\n")
rep("((1 << 41) if Q_E2 else 0)", "((1 << 41) if Q_E2 == 1 else 0) | ((1 << 43) if Q_E2 == 2 else 0) | ((1 << 42) if Q_RC else 0)")
open(dst, "w").write(s)
import os; os.remove(dst + ".tmp")
print("wrote", dst)
