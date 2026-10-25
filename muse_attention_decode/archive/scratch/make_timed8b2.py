import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_t8b"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long gtime() { unsigned long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t; }\n#define STAMPT(i, th) if (threadIdx.x == (th)) p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = gtime()\nDEVI int cluster_rank()", 1)
k0 = s.index("__global__ void __launch_bounds__(NT8, 1) attn8b_kernel(Params p, int chunk) {")
k1 = s.index("template <int OCC>   // CTAs per SM")
body = s[k0:k1]
def ins(after, text, nth=1):
    global body
    i = -1
    for _ in range(nth):
        i = body.index(after, i + 1)
    j = i + len(after)
    body = body[:j] + text + body[j:]
def insb(before, text, nth=1):
    global body
    i = -1
    for _ in range(nth):
        i = body.index(before, i + 1)
    body = body[:i] + text + body[i:]
ins("attn8b_kernel(Params p, int chunk) {\n", "  STAMPT(0, 0);\n")
ins("  const int nseg = sseg[4 * 64];\n", "  STAMPT(1, 0); if (threadIdx.x == 0) p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + 15] = nseg;\n")
insb("    // ---- 4c. consumer 1 hands its partial", "    if (sg == 0) { STAMPT(2, 128); STAMPT(3, 256); }\n")
insb("    // ---- 5. this segment's partial is out", "    if (sg == 0) STAMPT(4, 0);\n")
ins("      while (*reinterpret_cast<volatile int*>(actr) < parts) __nanosleep(64);\n", "      if (sg == 0) { p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + 5] = gtime(); }\n")
insb("    __syncthreads();\n    if (tid == 0) {\n      if (atomicAdd(dctr, 1) == parts - 1)", "    if (sg == nseg - 1) STAMPT(6, 0);\n")
s = s[:k0] + body + s[k1:]
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 16, dtype=torch.int64, device='cuda')", 1)
open(dst, "w").write(s)
