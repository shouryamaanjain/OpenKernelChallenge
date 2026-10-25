# Make a timed copy of a submission: inserts %globaltimer stamps at marker comments "// ---- N." in
# the kernel (and kernel start/end), writing 8 stamps per CTA into a DBG buffer.
import re, sys
src, dst, modname = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{modname}"', s)
s = s.replace("  float qk_scale;    // sm_scale * qk_scale_factor\n};", "  float qk_scale;    // sm_scale * qk_scale_factor\n  unsigned long long* dbg;\n};", 1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long gtime() { unsigned long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t; }\n#define STAMP(i) if (threadIdx.x == 0) p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 8 + (i)] = gtime()\nDEVI int cluster_rank()", 1)
k = s.index("__global__ void")
body_start = s.index("{", k) + 1
s = s[:body_start] + "\n  STAMP(0);" + s[body_start:]
for n in range(1, 8):
    s = s.replace(f"  // ---- {n}.", f"  STAMP({n});\n  // ---- {n}.", 1)
s = s.replace("         int64_t K, int64_t C, int64_t chunk, double qk_scale) {\n  Params p;", "         int64_t K, int64_t C, int64_t chunk, double qk_scale, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());")
s = s.replace("         int64_t K, int64_t C, int64_t chunk, double qk_scale);", "         int64_t K, int64_t C, int64_t chunk, double qk_scale, torch::Tensor dbg);")
s = s.replace("cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])\n    return out", "cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"], DBG)\n    return out")
s = s.replace("_mod = None\n_bufs = {}", "_mod = None\n_bufs = {}\nDBG = torch.zeros(8192 * 8, dtype=torch.int64, device='cuda')")
open(dst, "w").write(s)
