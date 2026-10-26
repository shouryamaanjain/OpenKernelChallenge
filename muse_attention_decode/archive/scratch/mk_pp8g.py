# Per-phase clock profile of the attn8g consumer loop + transposer loop. usage: mk_pp8g.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
s = s.replace("struct Params {", "struct Params {\n  long long* ph;", 1)
s = s.replace("DEVI uint32_t smem_u32(", 'DEVI uint32_t CK() { uint32_t r; asm volatile("mov.u32 %0, %%clock;" : "=r"(r) :: "memory"); return r; }\nDEVI uint32_t smem_u32(', 1)
s = s.replace("int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {",
              "int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor ph) {", 1)
s = s.replace("  Params p;\n", "  Params p;\n  p.ph = reinterpret_cast<long long*>(ph.data_ptr());\n", 1)
s = s.replace("int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale);",
              "int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor ph);", 1)
s = s.replace("\n_mod = None\n", "\n_mod = None\nPH = torch.zeros(4096 * 64, dtype=torch.int64, device='cuda')\n", 1)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])\n    return out', 'cfg["sm_scale"] * cfg["qk_scale_factor"], PH)\n    return out', 1)
k0 = s.index("__global__ void __launch_bounds__(NTG, 1) attn8g_kernel")
def ins(anchor, text, after=True, start=None):
    global s
    i = s.find(anchor, start if start is not None else k0)
    assert i >= 0, anchor
    j = i + len(anchor) if after else i
    s = s[:j] + text + s[j:]
    return j
# consumer
j = ins("    issue_qk(cw);\n    wg_commit();\n    wg_wait0();\n", "    uint32_t tA = 0, tB = 0, tC = 0, tD = 0; int nit = 0;\n")
j = ins("    for (int it = cw; it < ntiles; it += 2) {\n", "      uint32_t c0 = CK();\n", start=j)
j = ins("      issue_pv(it);\n", "      uint32_t c2 = CK();\n", after=False, start=j)
j = ins("      issue_pv(it);\n", "      uint32_t c3 = CK(); tA += c2 - c0; tB += c3 - c2;\n", start=j)
j = ins("      issue_qk(it + 2);\n", "      uint32_t c4 = CK(); tC += c4 - c3;\n", start=j)
j = ins("      wg_commit();\n      wg_wait0();\n", "      uint32_t c5 = CK(); tD += c5 - c4; nit++;\n", start=j)
j = ins("    float m[2] = {R[0] * 0.125f, R[1] * 0.125f};", "    if ((threadIdx.x & 127) == 0) { long long* r = p.ph + (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 64 + cw * 8; r[0] = tA; r[1] = tB; r[2] = tC; r[3] = tD; r[4] = nit; }\n", after=False, start=j)
# transposer
jt = s.index("    // ---- 3t. transposer: V tile -> V^T", k0)
jt = ins("    for (int it = 0; it < ntiles; it++) {\n      mbar_wait_cta(kfull0 + 8 * (it % H_ST), (it / H_ST) & 1);\n", "", start=jt)
s = s.replace("    for (int it = 0; it < ntiles; it++) {\n      mbar_wait_cta(kfull0 + 8 * (it % H_ST), (it / H_ST) & 1);\n      if (it >= H_NVT) mbar_wait_cta(empty0 + 8 * ((it - H_NVT) % H_ST), ((it - H_NVT) / H_ST) & 1);\n",
              "    uint32_t xK = 0, xE = 0, xW = 0; int xn = 0;\n    for (int it = 0; it < ntiles; it++) {\n      uint32_t x0 = CK();\n      mbar_wait_cta(kfull0 + 8 * (it % H_ST), (it / H_ST) & 1);\n      uint32_t x1 = CK(); xK += x1 - x0;\n      if (it >= H_NVT) mbar_wait_cta(empty0 + 8 * ((it - H_NVT) % H_ST), ((it - H_NVT) / H_ST) & 1);\n      uint32_t x2 = CK(); xE += x2 - x1;\n", 1)
s = s.replace("      fence_async_smem();\n      __syncwarp();\n      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % H_NVT)); mbar_arrive(vlfree0 + 8 * (it % H_NVL)); }\n    }\n",
              "      fence_async_smem();\n      __syncwarp();\n      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % H_NVT)); mbar_arrive(vlfree0 + 8 * (it % H_NVL)); }\n      xW += CK() - x2; xn++;\n    }\n    if (threadIdx.x == 128) { long long* r = p.ph + (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 64 + 32; r[0] = xK; r[1] = xE; r[2] = xW; r[3] = xn; }\n", 1)
open(dst, "w").write(s)
print("wrote", dst)
