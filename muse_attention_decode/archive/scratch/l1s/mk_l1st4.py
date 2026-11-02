# timeline variant of a lean1s build: clock64 stamps (lane 0 of warps) straight to a global buffer (p.gpart), + globaltimer at start
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
s = re.sub(r'load_inline\("muse_attn_v\d+\w*"', f'load_inline("{mod}"', s, count=1)
k0 = s.index("__global__ void __launch_bounds__(L1_NT, 1) lean1s_kernel(Params p) {")
k1 = s.index("\n}\n", k0)
body = s[k0:k1]
def ins(anchor, stamp, after=True, cnt=1):
    global body
    assert body.count(anchor) == cnt, (body.count(anchor), anchor)
    body = body.replace(anchor, anchor + stamp if after else stamp + anchor)
ST = lambda i, cond="lane == 0": f"\n  if ({cond}) {{ long long __c; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(__c)); reinterpret_cast<long long*>(p.gpart)[((size_t)blockIdx.y * 16 + blockIdx.x) * 64 + ({i})] = __c; }}\n"
ins("  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;\n",
    "  if (threadIdx.x == 0) { long long __c, __g; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(__c)); asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(__g));"
    " reinterpret_cast<long long*>(p.gpart)[((size_t)blockIdx.y * 16 + blockIdx.x) * 64] = __c; reinterpret_cast<long long*>(p.gpart)[((size_t)blockIdx.y * 16 + blockIdx.x) * 64 + 63] = __g; }\n")
ins("  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);\n", "  if (P == -12345) return;" + ST(1, "tid == 0"))
ins("  float sn, cn;   // RoPE", ST("2 + warp", "lane == 0 && ent[0] != -12345"), after=False)
ins("  __syncwarp();\n\n  // ---- 5.", ST("10 + warp"), after=False)
ins("  float l = __low2float(l2) + __high2float(l2);\n", ST("18 + warp", "lane == 0 && __low2float(l2) != -12345.f"), after=False)
ins("      cluster_wait();\n      const uint32_t bar = map_rank(smem_u32(rxbar), r);\n", ST("26 + warp"), after=False)
ins("      if (lane == 0) st_async_v2(map_rank(smem_u32(RXml) + rank * 8, r), (VAR & 2) ? L : M, (VAR & 2) ? 0.f : L, bar);\n", ST("34 + warp"))
ins("  mbar_wait(smem_u32(rxbar), 0);\n", ST(42))
ins("  uint4 kr[2], vr[2];\n", ST("44 + (warp & 3)", "lane == 0 && warp < 4 && sn != -12345.f"), after=False)
ins("  if (VAR & 8) cp_commit();\n", ST("48 + (warp & 3)", "lane == 0 && warp < 4"))
ins("  if (VAR & 8) cp_commit();\n", ST("52 + (warp & 3)", "lane == 0 && warp < 4 && kr[0].x != 0x12345u"))
ins("  if (VAR & 8) cp_commit();\n", ST("56 + (warp & 3)", "lane == 0 && warp < 4 && vr[1].w != 0x12345u"))
body = body + ST(43)
s = s[:k0] + body + s[k1:]
n0 = s.count("torch::Tensor inv_freq, torch::Tensor out, int64_t B, double qk_scale, int64_t var) {\n  Params p = {};")
s = s.replace("torch::Tensor inv_freq, torch::Tensor out, int64_t B, double qk_scale, int64_t var) {\n  Params p = {};",
              "torch::Tensor inv_freq, torch::Tensor out, int64_t B, double qk_scale, int64_t var) {\n  Params p = {};\n  p.gpart = reinterpret_cast<float*>(PHBUF);", 1)
assert n0 >= 1, "run_lean1s signature not found"
s = s.replace("void run_lean1s(torch::Tensor qkv,", "long long* PHBUF = nullptr;\nvoid set_ph(torch::Tensor t) { PHBUF = reinterpret_cast<long long*>(t.data_ptr()); }\nvoid run_lean1s(torch::Tensor qkv,", 1)
s = s.replace("std::vector<int64_t> cluster_caps();\n", "std::vector<int64_t> cluster_caps();\nvoid set_ph(torch::Tensor t);\n", 1)
s = s.replace('"run_lean1s", "cluster_caps"]', '"run_lean1s", "cluster_caps", "set_ph"]', 1)
open(dst, "w").write(s)
print("wrote", dst)
