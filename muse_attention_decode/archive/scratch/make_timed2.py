# Timed copy of the q_len-1 kernel (attn_kernel<L>): %globaltimer stamps at fixed points, 16 per CTA.
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_t2"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long gtime() { unsigned long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t; }\n#define STAMP(i) if (threadIdx.x == 0) p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = gtime()\nDEVI int cluster_rank()", 1)
k0 = s.index("__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p, int chunk) {")
k1 = s.index("// ---------------------------------------------------------------- q_len 8: FP8 wgmma kernel") if "q_len 8: FP8 wgmma kernel" in s else len(s)
body = s[k0:k1]
def ins(after, text, b):
    assert after in b, after[:60]
    return b.replace(after, after + text, 1)
body = ins("attn_kernel(Params p, int chunk) {\n", "  STAMP(0);\n", body)
body = ins("    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;\n  }\n", "  STAMP(1);  // s known (sliding)\n", body)
body = ins("  const bool has_new = p1 > s;\n  cp_wait<1>();\n  __syncthreads();\n", "  STAMP(2);  // staging landed\n", body)
body = ins("  cp_wait<0>();\n  __syncthreads();\n  for (int tl = 0; tl < STAGES - 1; tl++) { issue_gather(tl); cp_commit(); }\n", "  STAMP(4);  // idx landed, first gathers issued\n", body)
body = body.replace("  cp_wait<0>();\n  __syncthreads();\n  STAMP(4);", "  STAMP(3);  // q prep done\n  cp_wait<0>();\n  __syncthreads();\n  STAMP(4);", 1) if False else body
body = ins("  // ---- 3. main loop over the keys [p0, p1)\n", "  STAMP(5);\n", body)
body = ins("  // ---- 4. push this warp's partial rows to the CTAs that merge them\n", "  STAMP(6);\n", body)
body = ins(body[body.index("  // ---- 5. merge this CTA"):body.index("\n", body.index("  // ---- 5. merge this CTA")) + 1], "  STAMP(7);\n", body)
body = ins("  mbar_wait(smem_u32(rxbar), 0);\n", "  STAMP(8);\n", body)
body = body.replace("  if (p.K == 1) return;\n  __threadfence();", "  STAMP(9);\n  if (p.K == 1) return;\n  __threadfence();", 1)
# first tile data arrival: inside the loop after the wait for it == 0
body = body.replace("    cp_wait<STAGES - 1>();\n    __syncthreads();\n", "    cp_wait<STAGES - 1>();\n    __syncthreads();\n    if (it == 0) STAMP(10);\n", 1)
s = s[:k0] + body + s[k1:]
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])\n    return out', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)\n    return out')
s = s.replace("_mod = None\n_bufs = {}", "_mod = None\n_bufs = {}\nDBG = torch.zeros(8192 * 16, dtype=torch.int64, device='cuda')")
open(dst, "w").write(s)
