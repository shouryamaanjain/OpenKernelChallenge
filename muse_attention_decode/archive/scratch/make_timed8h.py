# globaltimer stamps for attn8h: [CTA][16]
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_t8h"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long gtime() { unsigned long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t; }\n#define STAMPT(i, th) if (threadIdx.x == (th)) p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = gtime()\nDEVI int cluster_rank()", 1)
k0 = s.index("__global__ void __launch_bounds__(H_NT, OCC) attn8h_kernel(Params p, int chunk) {")
k1 = s.index("}  // namespace")
body = s[k0:k1]
def ins(after, text, nth=1):
    global body
    i = -1
    for _ in range(nth):
        i = body.index(after, i + 1)
    j = i + len(after)
    body = body[:j] + text + body[j:]
def insb(before, text):
    global body
    i = body.index(before)
    body = body[:i] + text + body[i:]
ins("attn8h_kernel(Params p, int chunk) {\n", "  STAMPT(0, 0);\n")
ins("  const bool has_new = p1 > s;\n  cp_wait<1>();\n  __syncthreads();\n", "  STAMPT(1, 0); STAMPT(2, 128);\n")
ins("    for (int tl = 0; tl < H_PD; tl++) { issue_gather(tl, false); cp_commit(); }\n", "    STAMPT(3, 0);\n")
ins("  fence_async_smem();\n  __syncthreads();\n\n  const int safe_lo", "", 1)
insb("  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;\n  const int safe_hi = min(p1, s + 1);\n  if (wg == 0) {\n    if (OCC", "  STAMPT(4, 128);\n")
ins("    cp_wait<0>();\n    if (OCC == 2)", "", 1)
insb("    cp_wait<0>();\n    if (OCC == 2)", "    STAMPT(5, 0);\n")
insb("    // ---- 4c. consumer 1 hands its partial", "    STAMPT(6, 128); STAMPT(7, 256);\n")
insb("      // push: row (token 2*warp + hf, head g)", "      STAMPT(8, 128);\n")
insb("    if (OCC == 2) asm volatile(\"setmaxnreg.dec.sync.aligned.u32 80;\\n\" ::: \"memory\"); else asm volatile(\"setmaxnreg.dec.sync.aligned.u32 168;\\n\" ::: \"memory\");\n  }\n  if (wg == 0) cluster_wait();", "    STAMPT(9, 128);\n")
ins("  mbar_wait(rxbar, 0);\n", "  STAMPT(10, 0);\n", 1)
insb("  if (p.K == 1) return;\n  __syncthreads();\n  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.Hkv + hkv)", "  STAMPT(11, 0);\n")
s = s[:k0] + body + s[k1:]
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 16, dtype=torch.int64, device='cuda')", 1)
open(dst, "w").write(s)
