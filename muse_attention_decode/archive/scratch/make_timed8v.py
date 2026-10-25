# globaltimer stamps for the L=8 kernel: [CTA][16]; thread 0 (producer), 128 (consumer 0), 256 (consumer 1).
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
s = re.sub(r'load_inline\("([a-z0-9_]+)"', lambda m: f'load_inline("{m.group(1)}_t8v"', s)
s = re.sub(r"(  float qk_scale;[^\n]*\n)(};)", r"\1  unsigned long long* dbg;\n\2", s, count=1)
s = s.replace("DEVI int cluster_rank()", "DEVI unsigned long long gtime() { unsigned long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t; }\n#define STAMPT(i, th) if (threadIdx.x == (th)) p.dbg[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = gtime()\nDEVI int cluster_rank()", 1)
k0 = s.index("attn8_kernel(Params p, int chunk) {")
k1 = s.index("}  // namespace")
body = s[k0:k1]
def ins(after, text, nth=1):
    global body
    i = -1
    for _ in range(nth):
        i = body.index(after, i + 1)
    j = i + len(after)
    body = body[:j] + text + body[j:]
ins("attn8_kernel(Params p, int chunk) {\n", "  STAMPT(0, 0);\n")
ins("  const bool has_new = p1 > s;\n  cp_wait<1>();\n  __syncthreads();\n", "  STAMPT(1, 0);\n")
ins("  fence_async_smem();   // Q8 and the ones rows are read by wgmma\n  __syncthreads();\n", "  STAMPT(2, 0);\n")
# end of producer loop
ins("    cp_wait<0>();\n", "    STAMPT(3, 0);\n", 2)
# consumer loop end (before push): find the push comment
i = body.index("    // ---- 4c. push partial rows")
body = body[:i] + "    STAMPT(4, 128); STAMPT(5, 256);\n" + body[i:]
ins("  mbar_wait(rxbar, 0);\n", "  STAMPT(6, 0);\n")
i = body.index("  if (p.K == 1) return;")
body = body[:i] + "  STAMPT(7, 0);\n" + body[i:]
ins("    cluster_wait();\n    const uint32_t rx_base = smem_u32(RX);\n", "    STAMPT(8, 128); STAMPT(9, 256);\n")
i = body.index("  if (wg == 0) cluster_wait();")
body = body[:i] + "  STAMPT(10, 128); STAMPT(11, 256);\n" + body[i:]
ins("    const Part4 a = merge_rows_h(RX + (act ? ri : 0) * PSTR_H, (size_t)nmine_max * PSTR_H,", "")
i = body.index("    const int j = row >> 4, qh = grp * 16 + (row & 15);\n    if (p.K == 1) {")
body = body[:i] + "    STAMPT(12, 0);\n" + body[i:]
s = s[:k0] + body + s[k1:]
s = re.sub(r"(double qk_scale)\) \{\n  Params p;", r"\1, torch::Tensor dbg) {\n  Params p;\n  p.dbg = reinterpret_cast<unsigned long long*>(dbg.data_ptr());", s)
s = re.sub(r"(double qk_scale)\);", r"\1, torch::Tensor dbg);", s)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])', 'cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)')
s = s.replace("_bufs = {}", "_bufs = {}\nDBG = torch.zeros(8192 * 16, dtype=torch.int64, device='cuda')", 1)
open(dst, "w").write(s)
