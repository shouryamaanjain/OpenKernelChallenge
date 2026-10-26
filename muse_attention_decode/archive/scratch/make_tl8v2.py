# Per-tile clock64 timeline of attn8v (v137 lineage): roles gatherer / transposer / consumer 0 / consumer 1, for the
# first CTA of clusters 0..NS-1. dbg layout: [slot][role 4][tile 256][event 4] int64; slot header at tile 255.
# dbgf (pt_prefetch >> 20): 1 = no gathers past the first ring fill, 2 = consumers skip the softmax.
import re, sys
src, dst, tag = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_{tag}"', s)
s = s.replace("  float qk_scale;    // sm_scale * qk_scale_factor\n};", "  float qk_scale;    // sm_scale * qk_scale_factor\n  long long* dbg;\n  int dbgf;\n};", 1)
s = s.replace("DEVI uint32_t smem_u32(const void* p)", "#define TLS(role, tl, ev) do { if (tl_on && (tl) < 255) p.dbg[(((size_t)blockIdx.y * 4 + (role)) * 256 + (tl)) * 4 + (ev)] = clock64(); } while (0)\nDEVI uint32_t smem_u32(const void* p)", 1)
k0 = s.index("__global__ void __maxnreg__(120) attn8v_kernel(Params p, int chunk) {")
k1 = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA", k0)
b = s[k0:k1]
def rep(old, new, cnt=1):
    global b
    assert b.count(old) >= cnt, old
    b = b.replace(old, new, cnt)
rep("  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;\n",
    "  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;\n  const bool tl_on = blockIdx.x == 0 && blockIdx.y < 8 && (tid & 127) == 0;\n  if (tl_on) p.dbg[(((size_t)blockIdx.y * 4 + wg) * 256 + 255) * 4] = clock64();\n")
# gatherer
rep("      named_bar(1, 128);    // ... everyone's\n      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % ST8));\n",
    "      named_bar(1, 128);    // ... everyone's\n      TLS(0, it, 0);\n      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % ST8));\n")
rep("      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);\n      if (it >= 1 && it + PD8 < ntiles)",
    "      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);\n      TLS(0, it, 1);\n      if (it >= 1 && it + PD8 < ntiles)")
rep("      issue_gather(it + PD8, true);\n      issue_idx(it + 2 * PD8);\n      cp_commit();\n    }\n",
    "      TLS(0, it, 2);\n      if (!(p.dbgf & 1)) issue_gather(it + PD8, true);\n      issue_idx(it + 2 * PD8);\n      cp_commit();\n      TLS(0, it, 3);\n    }\n")
# transposer
rep("      mbar_wait_cta(kfull0 + 8 * (it % ST8), (it / ST8) & 1);   // V landing of tile it complete\n",
    "      mbar_wait_cta(kfull0 + 8 * (it % ST8), (it / ST8) & 1);   // V landing of tile it complete\n      TLS(1, it, 0);\n")
rep("      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);   // V^T slot free\n",
    "      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);   // V^T slot free\n      TLS(1, it, 1);\n")
rep("      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % NVT)); mbar_arrive(vlfree0 + 8 * (it % NVL)); }\n",
    "      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % NVT)); mbar_arrive(vlfree0 + 8 * (it % NVL)); }\n      TLS(1, it, 2);\n")
# consumers
rep("    for (int it = cw; it < ntiles; it += 2) {\n", "    for (int it = cw; it < ntiles; it += 2) {\n      TLS(2 + cw, it, 0);\n")
if "      wg_wait0();   // P.V of tile it - 2 done" in b:
    rep("      wg_wait0();   // P.V of tile it - 2 done", "      TLS(2 + cw, it, 1);\n      wg_wait0();   // P.V of tile it - 2 done")
    rep("      mbar_wait_cta(vtfull0 + 8 * (it % NVT), (it / NVT) & 1);\n",
        "      mbar_wait_cta(vtfull0 + 8 * (it % NVT), (it / NVT) & 1);\n      TLS(2 + cw, it, 2);\n")
else:
    rep("      mbar_wait_cta(vtfull0 + 8 * (it % NVT), (it / NVT) & 1);\n",
        "      TLS(2 + cw, it, 1);\n      mbar_wait_cta(vtfull0 + 8 * (it % NVT), (it / NVT) & 1);\n      TLS(2 + cw, it, 2);\n")
if "      wg_wait0();   // P.V of tile it - 2 done" in b:
    rep("      issue_pv(it);\n      wg_commit();\n    }\n", "      issue_pv(it);\n      wg_commit();\n      TLS(2 + cw, it, 3);\n    }\n")
else:
    rep("      issue_pv(it);\n      issue_qk(it + 2);\n      wg_commit();\n      wg_wait0();\n",
        "      issue_pv(it);\n      issue_qk(it + 2);\n      wg_commit();\n      wg_wait0();\n      TLS(2 + cw, it, 3);\n")
# consumers skip the softmax (dbgf & 2): jump straight to issue_pv

s = s[:k0] + b + s[k1:]
s = s.replace("  p.pt_prefetch = pt_prefetch;\n  cudaStream_t st", "  p.pt_prefetch = pt_prefetch;\n  p.dbg = reinterpret_cast<long long*>(dbg.data_ptr());\n  p.dbgf = (int)(pt_prefetch >> 20);\n  cudaStream_t st", 1)
s = re.sub(r"(int64_t pt_prefetch, double qk_scale)\) \{", r"\1, torch::Tensor dbg) {", s)
s = re.sub(r"(int64_t pt_prefetch, double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])\n    return out', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)\n    return out')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8 * 4 * 256 * 4, dtype=torch.int64, device='cuda')\nDBGF = 0", 1)
s = s.replace("                  | (2048 if (headf and DEEP_HEADF) else 0),", "                  | (2048 if (headf and DEEP_HEADF) else 0) | (DBGF << 20),")
open(dst, "w").write(s)
print("ok")
