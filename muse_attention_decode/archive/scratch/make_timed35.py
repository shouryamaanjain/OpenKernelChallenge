# globaltimer stamps for the v35-style L=1 kernel (thread 0 of each CTA).
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_t35"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long gtime() { unsigned long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t; }\n#define STAMP(i) if (threadIdx.x == 0) p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = gtime()\nDEVI int cluster_rank()", 1)
k0 = s.index("__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p, int chunk) {")
k1 = s.index("__global__ void __launch_bounds__(NT8, 1) attn8_kernel")
body = s[k0:k1]
def ins(after, text):
    global body
    assert after in body, after[:70]
    body = body.replace(after, after + text, 1)
def insb(before, text):
    global body
    assert before in body, before[:70]
    body = body.replace(before, text + before, 1)
ins("attn_kernel(Params p, int chunk) {\n", "  STAMP(0);\n")
ins("    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;\n  }\n", "  STAMP(1);\n")
ins("  const bool has_new = p1 > s;\n  cp_wait<1>();\n  __syncthreads();\n", "  STAMP(2);\n")
ins("  cp_wait<0>();\n  __syncthreads();\n  // the first tiles' gathers fly while the query/key/value rows are prepared\n", "  STAMP(3);\n")
ins("  for (int tl = 0; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); }\n", "  STAMP(4);\n")
insb("  __syncthreads();\n  if (has_new) patch_new();\n", "  STAMP(5);\n")
ins("    __syncthreads();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled\n", "    if (it == 0) STAMP(6);\n")
insb("  // ---- 4. push this warp's partial rows to the CTAs that merge them\n", "  STAMP(7);\n")
ins("  mbar_wait(smem_u32(rxbar), 0);\n", "  STAMP(8);\n")
i = body.index("  if (p.K == 1) return;")
body = body[:i] + "  STAMP(9);\n" + body[i:]
ins("  cluster_wait();\n  const uint32_t rx_base = smem_u32(RX), bar_base = smem_u32(rxbar);\n", "  STAMP(10);\n")
insb("  // ---- 5. merge this CTA's rows", "  STAMP(11);\n")
insb("    Part4 a;\n    a.m = fmaxf(", "    STAMP(12);\n")
insb("    auto combine = [&](float m2, float l2, float4 o2) {", "    STAMP(13);\n")
insb("    const bool fin = act && gsub == 0;", "    STAMP(14);\n")
s = s[:k0] + body + s[k1:]
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 16, dtype=torch.int64, device='cuda')", 1)
open(dst, "w").write(s)
