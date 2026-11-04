# Phase stamps inside the layer's attn_kernel (on top of bstamp.py's entry / exit event log): per CTA, plain stores of
# %globaltimer by thread 0 into g_ph_at[cta * 16 + kid] (no atomics: they would queue behind co-resident TMA streams).
# kids: 1 pre-wait gathers issued | 2 PDL wait returned | 3 rows processed (patch_new done) | 4 first tile landed |
# 5 loop + in-CTA merge done (before cluster_wait) | 6 cluster_wait returned | 7 rx mbarrier landed | 8 arrive_last returned |
# 15 config word (K << 16 | C << 8 | ntiles).  usage: python3 ph55.py stamped_in.py out.py
import sys
s = open(sys.argv[1]).read()


def ins_after(anchor, text, count=1):
    global s
    n = s.count(anchor)
    assert n == count, (n, anchor[:90])
    s = s.replace(anchor, anchor + text)


def ST(k):
    return ("\nif (threadIdx.x == 0) { unsigned long long _t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(_t)); "
            "g_ph_at[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + " + str(k) + "] = _t; }\n")


# storage + export next to the attention module's event log
ins_after("__device__ unsigned int g_evn_at;\n", "__device__ unsigned long long g_ph_at[8192 * 16];\n")
ins_after("void at_events(torch::Tensor out) {", "")
exp = r"""
void at_phases(torch::Tensor out) {
  cudaMemcpyFromSymbol(out.data_ptr(), g_ph_at, sizeof(unsigned long long) * 8192 * 16);
  cudaMemset((void*)0, 0, 0);
  static unsigned long long* z = nullptr;
  if (!z) { cudaMalloc(&z, sizeof(unsigned long long) * 8192 * 16); cudaMemset(z, 0, sizeof(unsigned long long) * 8192 * 16); }
  cudaMemcpyToSymbol(g_ph_at, z, sizeof(unsigned long long) * 8192 * 16, 0, cudaMemcpyDeviceToDevice);
}
"""
k = s.index("void at_events(torch::Tensor out) {")
s = s[:k] + exp + s[k:]
ins_after("\nvoid at_events(torch::Tensor out);\n", "void at_phases(torch::Tensor out);\n")
assert s.count('"at_events"]') == 1
s = s.replace('"at_events"]', '"at_events", "at_phases"]')

# sites inside attn_kernel
ins_after("{ issue_gather(tl, false); cp_commit(); }\nif (p.ltrig == 1)", "")
s = s.replace("for (int tl = 0; tl < (D1S ? 2 : (FB ? 1 : STAGES - 1)); tl++) { issue_gather(tl, false); cp_commit(); }\n",
              "for (int tl = 0; tl < (D1S ? 2 : (FB ? 1 : STAGES - 1)); tl++) { issue_gather(tl, false); cp_commit(); }\n" + ST(1)
              + "if (threadIdx.x == 0) g_ph_at[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + 15] = ((unsigned long long)p.K << 16) | ((unsigned long long)C << 8) | (unsigned long long)ntiles;\n", 1)
ins_after('asm volatile("griddepcontrol.wait;" ::: "memory");\nif (p.ltrig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n', ST(2))
ins_after("if (has_new) patch_new();\n", ST(3))
ins_after("cp_wait<STAGES - 2>();\ncsync();\nissue_gather(it + STAGES - 1, true);\n", "if (it == 0) {" + ST(4) + "}\n")
ins_after("cp_wait<0>();\n__syncthreads();\nconst int tl = warp >> 1;\n", ST(4))
s = s.replace("cluster_wait();\nconst uint32_t rx_base = smem_u32(RX), bar_base = smem_u32(rxbar);\n",
              ST(5) + "cluster_wait();\n" + ST(6) + "const uint32_t rx_base = smem_u32(RX), bar_base = smem_u32(rxbar);\n", 1)
import re as _re
_m = _re.search(r'^ATTN_SRC\s*=\s*r?\"\"\"', s, _re.M)
_j = s.index('\"\"\"', _m.end())
_a = s[_m.end():_j]
n_rx = _a.count("mbar_wait(smem_u32(rxbar), 0);\n")
_a = _a.replace("mbar_wait(smem_u32(rxbar), 0);\n", "mbar_wait(smem_u32(rxbar), 0);\n" + ST(7))
s = s[:_m.end()] + _a + s[_j:]
ins_after("if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, Kp);\n", ST(8))

# finer stamps in the post-wait rows phase (kids 9-14); kid 14 is written by the thread that runs mbar_init (tid NTHR - 32)
def ST_T(k, cond):
    return ("\nif (" + cond + ") { unsigned long long _t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(_t)); "
            "g_ph_at[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + " + str(k) + "] = _t; }\n")
a0 = "csync();\nif (tid == NTHR - 32) {\nmbar_init(smem_u32(rxbar), 1);\nmbar_arrive_expect_tx(smem_u32(rxbar), (uint32_t)(nmine * NC * (L == 1 ? 136 : 264)));\n}\ncluster_arrive();\n"
assert s.count(a0) == 1, s.count(a0)
s = s.replace(a0, ST(9) + "csync();\n" + ST(10) + "if (tid == NTHR - 32) {\nmbar_init(smem_u32(rxbar), 1);\n" + ST_T(14, "threadIdx.x == NTHR - 32")
              + "mbar_arrive_expect_tx(smem_u32(rxbar), (uint32_t)(nmine * NC * (L == 1 ? 136 : 264)));\n}\ncluster_arrive();\n" + ST(11))
a1 = "for (int k = tid; k < nmine * 32; k += NTHR) {\nconst float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);"
assert s.count(a1) == 1, s.count(a1)
s = s.replace(a1, ST(12) + a1)
a2 = "if constexpr (FB == 2) { for (int tl = 1; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); } }\ncsync();\nif (has_new) patch_new();\n"
assert s.count(a2) == 1, s.count(a2)
s = s.replace(a2, "if constexpr (FB == 2) { for (int tl = 1; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); } }\n" + ST(13) + "csync();\nif (has_new) patch_new();\n")
s = s.replace('"muse_layer_attnph', '"muse_layer_attnphz')
open(sys.argv[2], "w").write(s)
print("wrote", sys.argv[2], len(s), "rx sites", n_rx)
