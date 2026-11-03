# probe43 (check-only): H200 phase timelines of attn_kernel (decode16 / decode32 sliding, decode1 full) via globaltimer stamps
# (one thread per point) into a buffer named by a __constant__ pointer; kernel_fn = v501 behaviour otherwise.
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v561.py").read()
def rep_in(region_start, region_end_pat, old, new, cnt=1):
    global src
    i0 = src.index(region_start); i1 = src.index(region_end_pat, i0)
    seg = src[i0:i1]
    n = seg.count(old)
    assert n == cnt, (n, old[:90])
    src = src[:i0] + seg.replace(old, new) + src[i1:]
def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:90])
    src = src.replace(old, new)
rep("constexpr int QPL = PQ ? 2 : 1;   // query planes in shared memory",
    """constexpr int QPL = PQ ? 2 : 1;   // query planes in shared memory
__constant__ long long* c_ph;   // probe43: per-CTA stamp rows [cta][64] (globaltimer ns); null = off
#define PSTAMP(i) do { long long* _ph = c_ph; if (_ph) { long long _g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_g)); \\
  _ph[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 64 + (i)] = _g; } } while (0)""")
A0 = "__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {"
END = "\n}\n"
rep_in(A0, END, "  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;\n",
       "  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;\n  if (tid == 0) PSTAMP(0);\n")
rep_in(A0, END, "  const int s = __ldg(p.seq_lens + b);\n", "  const int s = __ldg(p.seq_lens + b);\n  if (tid == 0 && s != -12345) PSTAMP(16);\n")
rep_in(A0, END, "  for (int tl = 0; tl < (D1S ? 2 : (FB ? 1 : STAGES - 1)); tl++) { issue_gather(tl, false); cp_commit(); }\n",
       "  for (int tl = 0; tl < (D1S ? 2 : (FB ? 1 : STAGES - 1)); tl++) { issue_gather(tl, false); cp_commit(); }\n  if (tid == 0) PSTAMP(14);\n")
rep_in(A0, END, "  if (L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2) {\n    cp_wait<0>();\n    __syncthreads();\n",
       "  if (L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2) {\n    cp_wait<0>();\n    __syncthreads();\n    if (tid == 0) PSTAMP(2);\n")
rep_in(A0, END, "    csync();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled\n",
       "    csync();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled\n    if (it == 0 && tid == 0) PSTAMP(2);\n")
rep_in(A0, END, "  // ---- 4. push this warp's partial rows to the CTAs that merge them\n  cluster_wait();\n",
       "  // ---- 4. push this warp's partial rows to the CTAs that merge them\n  if (tid == 0) PSTAMP(5);\n  cluster_wait();\n  if (tid == 0) PSTAMP(9);\n")
rep_in(A0, END, "  if (Kp == 1) return;\n  if constexpr (E2D) {", "  if (tid == 0) PSTAMP(11);\n  if (Kp == 1) return;\n  if constexpr (E2D) {")

rep_in(A0, END, "  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, Kp);\n  csync();\n  if (s_flag[0] == 0) return;\n",
       "  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, Kp);\n  if (tid == 0) PSTAMP(12);\n  csync();\n  if (s_flag[0] == 0) return;\n")
rep("    finalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, act);\n  }\n}\n",
       "    finalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, act);\n  }\n  if (tid == 0) PSTAMP(13);\n}\n")
rep("std::vector<int64_t> cluster_caps() {", """void set_ph(torch::Tensor t) { long long* q = t.numel() ? reinterpret_cast<long long*>(t.data_ptr()) : nullptr; cudaMemcpyToSymbol(c_ph, &q, sizeof(q)); }
std::vector<int64_t> cluster_caps() {""")
rep("std::vector<int64_t> cluster_caps();\n\"\"\"", "std::vector<int64_t> cluster_caps();\nvoid set_ph(torch::Tensor t);\n\"\"\"")
rep('functions=["run", "run_lean8s", "run_lean1s", "cluster_caps"]', 'functions=["run", "run_lean8s", "run_lean1s", "cluster_caps", "set_ph"]')
rep('load_inline("muse_attn_v561"', 'load_inline("muse_attn_p45"')
body = open("/home/ubuntu/okc-work/muse_attention_decode/scratch/p46/probe46_body.py").read()
src = src + body
open("/home/ubuntu/okc-work/muse_attention_decode/sub_probe46.py", "w").write(src)
print("ok", len(src))
