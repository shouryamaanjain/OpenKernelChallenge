# Timed copy of the q_len-8 kernel (attn8_kernel): %globaltimer stamps, 16 per CTA.
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_t8"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long gtime() { unsigned long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t; }\n#define STAMPT(i, th) if (threadIdx.x == (th)) p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = gtime()\nDEVI int cluster_rank()", 1)
k0 = s.index("__global__ void __launch_bounds__(NT8, 1) attn8_kernel(Params p, int chunk) {")
body = s[k0:]
def ins(after, text):
    global body
    assert after in body, after[:70]
    body = body.replace(after, after + text, 1)
def insb(before, text):
    global body
    assert before in body, before[:70]
    body = body.replace(before, text + before, 1)
ins("attn8_kernel(Params p, int chunk) {\n", "  STAMPT(0, 0);\n")
ins("    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;\n  }\n", "  STAMPT(1, 0);  // s known\n")
ins("  const bool has_new = p1 > s;\n  cp_wait<1>();\n  __syncthreads();\n", "  STAMPT(2, 0);  // staging landed\n")
insb("  cp_wait<0>();\n  fence_async_smem();   // Q8 is read by wgmma\n  __syncthreads();\n", "  STAMPT(3, 0);  // q prep done\n")
ins("  cp_wait<0>();\n  fence_async_smem();   // Q8 is read by wgmma\n  __syncthreads();\n", "  STAMPT(4, 0);  // prologue done\n")
ins("      __syncwarp();         // ... and the entries the other lanes of this warp loaded\n", "      if (it == 0) STAMPT(5, 0);  // tile 0 landed\n")
ins("      mbar_arrive(full0 + 8 * (it % ST8));\n      issue_gather(it + PD8);", "\n      if (it == 0) STAMPT(6, 0);  // tile 0 converted")
ins("      fence_f(sacc);\n      const int pos0 = p0 + it * TILE;\n", "      if (it == 0) STAMPT(7, 128);  // tile 0 S ready\n")
insb("    // ---- 4c. push partial rows", "    STAMPT(8, 128);  // loop done\n")
ins("  if (wg == 0) cluster_wait();\n", "  STAMPT(9, 128);  // pushed\n")
ins("  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters\n  mbar_wait(rxbar, 0);\n", "  STAMPT(10, 0);  // partials arrived\n")
s = s[:k0] + body
# final stamp at kernel end: before the last closing of attn8 -> find 'if (p.K == 1) return;' in attn8 body
k0 = s.index("__global__ void __launch_bounds__(NT8, 1) attn8_kernel(Params p, int chunk) {")
i = s.index("  if (p.K == 1) return;", k0)
s = s[:i] + "  STAMPT(11, 0);  // merged + finalized (K == 1)\n" + s[i:]
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 16, dtype=torch.int64, device='cuda')", 1)
open(dst, "w").write(s)
