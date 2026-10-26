# Fine-grained consumer timeline for attn8v (v137 / v139 loop shapes). dbg: [slot 8][role 4][tile 256][event 8] int64.
# consumer events: 0 top, 1 after QK wait, 2 after ping-pong wait, 3 exps issued, 4 after PV(it-2) wait (v139) ,
#                  5 QK(it+2) issued, 6 after vtfull wait, 7 end. gatherer/transposer as in make_tl8v.
import re, sys
src, dst, tag = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_{tag}"', s)
s = s.replace("  float qk_scale;    // sm_scale * qk_scale_factor\n};", "  float qk_scale;    // sm_scale * qk_scale_factor\n  long long* dbg;\n  int dbgf;\n};", 1)
s = s.replace("DEVI uint32_t smem_u32(const void* p)", "#define TLS(role, tl, ev) do { if (tl_on && (tl) < 255) p.dbg[(((size_t)blockIdx.y * 4 + (role)) * 256 + (tl)) * 8 + (ev)] = clock64(); } while (0)\nDEVI uint32_t smem_u32(const void* p)", 1)
k0 = s.index("__global__ void __maxnreg__(120) attn8v_kernel(Params p, int chunk) {")
k1 = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA", k0)
b = s[k0:k1]
def rep(old, new, cnt=1):
    global b
    assert b.count(old) >= cnt, old
    b = b.replace(old, new, cnt)
v139 = "      wg_wait0();   // P.V of tile it - 2 done" in b
rep("  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;\n",
    "  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;\n  const bool tl_on = blockIdx.x == 0 && blockIdx.y < 8 && (tid & 127) == 0;\n  if (tl_on) p.dbg[(((size_t)blockIdx.y * 4 + wg) * 256 + 255) * 8] = clock64();\n")
rep("      named_bar(1, 128);    // ... everyone's\n      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % ST8));\n",
    "      named_bar(1, 128);    // ... everyone's\n      TLS(0, it, 0);\n      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % ST8));\n")
rep("      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);\n      if (it >= 1 && it + PD8 < ntiles)",
    "      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);\n      TLS(0, it, 1);\n      if (it >= 1 && it + PD8 < ntiles)")
rep("      issue_gather(it + PD8, true);\n      issue_idx(it + 2 * PD8);\n      cp_commit();\n    }\n",
    "      TLS(0, it, 2);\n      if (!(p.dbgf & 1)) issue_gather(it + PD8, true);\n      issue_idx(it + 2 * PD8);\n      cp_commit();\n      TLS(0, it, 3);\n    }\n")
rep("      mbar_wait_cta(kfull0 + 8 * (it % ST8), (it / ST8) & 1);   // V landing of tile it complete\n",
    "      mbar_wait_cta(kfull0 + 8 * (it % ST8), (it / ST8) & 1);   // V landing of tile it complete\n      TLS(1, it, 0);\n")
rep("      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);   // V^T slot free\n",
    "      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);   // V^T slot free\n      TLS(1, it, 1);\n")
rep("      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % NVT)); mbar_arrive(vlfree0 + 8 * (it % NVL)); }\n",
    "      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % NVT)); mbar_arrive(vlfree0 + 8 * (it % NVL)); }\n      TLS(1, it, 2);\n")
# consumer
rep("    for (int it = cw; it < ntiles; it += 2) {\n", "    for (int it = cw; it < ntiles; it += 2) {\n      TLS(2 + cw, it, 0);\n")
if v139:
    rep("      if (it == cw) wg_wait0(); else wg_wait1();\n", "      if (it == cw) wg_wait0(); else wg_wait1();\n      TLS(2 + cw, it, 1);\n")
    rep("      if (PP8) named_bar(8 + cw, 256);\n", "      if (PP8) named_bar(8 + cw, 256);\n      TLS(2 + cw, it, 2);\n")
    rep("      if (PP8 && it + 1 < ntiles) named_arrive(8 + (cw ^ 1), 256);\n", "      TLS(2 + cw, it, 3);\n      if (PP8 && it + 1 < ntiles) named_arrive(8 + (cw ^ 1), 256);\n")
    rep("      wg_wait0();   // P.V of tile it - 2 done: O and the P registers are free\n", "      wg_wait0();   // P.V of tile it - 2 done: O and the P registers are free\n      TLS(2 + cw, it, 4);\n")
    rep("      issue_qk(it + 2);\n      wg_commit();\n      issue_pv(it);\n      wg_commit();\n    }\n",
        "      issue_qk(it + 2);\n      wg_commit();\n      TLS(2 + cw, it, 5);\n      issue_pv(it);\n      wg_commit();\n      TLS(2 + cw, it, 7);\n    }\n")
else:
    rep("      fence_f(sa);\n      fence_f(sb);\n      const int pos0", "      TLS(2 + cw, it, 1); TLS(2 + cw, it, 2);\n      fence_f(sa);\n      fence_f(sb);\n      const int pos0")
    rep("      #pragma unroll\n      for (int kk = 0; kk < 2; kk++) {\n        const float* d = ea + 16 * kk;", "      TLS(2 + cw, it, 3); TLS(2 + cw, it, 4);\n      #pragma unroll\n      for (int kk = 0; kk < 2; kk++) {\n        const float* d = ea + 16 * kk;")
    rep("      issue_pv(it);\n      issue_qk(it + 2);\n      wg_commit();\n      wg_wait0();\n",
        "      issue_pv(it);\n      TLS(2 + cw, it, 5);\n      issue_qk(it + 2);\n      wg_commit();\n      wg_wait0();\n      TLS(2 + cw, it, 7);\n")
rep("      mbar_wait_cta(vtfull0 + 8 * (it % NVT), (it / NVT) & 1);\n",
    "      mbar_wait_cta(vtfull0 + 8 * (it % NVT), (it / NVT) & 1);\n      TLS(2 + cw, it, 6);\n")
s = s[:k0] + b + s[k1:]
s = s.replace("  p.pt_prefetch = pt_prefetch;\n  cudaStream_t st", "  p.pt_prefetch = pt_prefetch;\n  p.dbg = reinterpret_cast<long long*>(dbg.data_ptr());\n  p.dbgf = (int)(pt_prefetch >> 20);\n  cudaStream_t st", 1)
s = re.sub(r"(int64_t pt_prefetch, double qk_scale)\) \{", r"\1, torch::Tensor dbg) {", s)
s = re.sub(r"(int64_t pt_prefetch, double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])\n    return out', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)\n    return out')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8 * 4 * 256 * 8, dtype=torch.int64, device='cuda')\nDBGF = 0", 1)
s = s.replace("                  | (2048 if (headf and DEEP_HEADF) else 0),", "                  | (2048 if (headf and DEEP_HEADF) else 0) | (DBGF << 20),")
open(dst, "w").write(s)
print("ok", "v139" if v139 else "v137")
