# timeline variant of a lean8s build: clock64 stamps (lane 0 of each warp) to a global buffer (p.gpart), globaltimer at start (63)
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
s = re.sub(r'load_inline\("muse_attn_v\d+\w*"', f'load_inline("{mod}"', s, count=1)
k0 = s.index("lean8s_kernel(Params p) {")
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
ins("  // ---- 2. keys:", ST(1, "tid == 0 && P != -12345"), after=False)
ins("  {   // RoPE table for positions P..P+7", ST("2 + warp", "lane == 0 && ent[0] != -12345"), after=False)
ins("  // ---- 4. the gathered rows as f16 tiles", ST("10 + warp", "lane == 0 && kr[0].x != 12345u"), after=False)
ins("  // ---- 5. warp (rg, kq):", ST("18 + warp"), after=False)
ins("  float mA = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));", ST("26 + warp", "lane == 0 && sc[0][0] != -12345.f"), after=False)
ins("  float o[8][4];\n", ST("34 + warp", "lane == 0 && zA != -12345.f"), after=False)
ins("  float lA = __low2float(lA2) + __high2float(lA2), lB", ST("42 + warp", "lane == 0 && o[0][0] != -12345.f"), after=False)
ins("      cluster_wait();\n      const uint32_t rxu = smem_u32(RXd), mlu = smem_u32(RXml), baru = smem_u32(rxbar);", ST("50 + warp"), after=False)
ins("    mbar_wait(smem_u32(rxbar), 0);\n    float a0 = 0.f, a1 = 0.f, ls = 0.f;\n", "", after=True)
body = body.replace("    mbar_wait(smem_u32(rxbar), 0);\n    float a0 = 0.f, a1 = 0.f, ls = 0.f;\n", "    mbar_wait(smem_u32(rxbar), 0);\n" + ST(58) + "    float a0 = 0.f, a1 = 0.f, ls = 0.f;\n", 1)
body = body + ST(59)
s = s[:k0] + body + s[k1:]
anchor = "torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, double qk_scale, int64_t var) {\n  Params p = {};"
assert s.count(anchor) >= 1
s = s.replace(anchor, anchor + "\n  p.gpart = reinterpret_cast<float*>(PHBUF);", 1)
s = s.replace("void run_lean8s(torch::Tensor qkv,", "long long* PHBUF = nullptr;\nvoid set_ph(torch::Tensor t) { PHBUF = reinterpret_cast<long long*>(t.data_ptr()); }\nvoid run_lean8s(torch::Tensor qkv,", 1)
s = s.replace("std::vector<int64_t> cluster_caps();\n", "std::vector<int64_t> cluster_caps();\nvoid set_ph(torch::Tensor t);\n", 1)
s = s.replace('"run_lean1s", "cluster_caps"]', '"run_lean1s", "cluster_caps", "set_ph"]', 1)
open(dst, "w").write(s)
print("wrote", dst)
