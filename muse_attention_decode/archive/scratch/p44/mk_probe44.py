# probe44 (check-only): H200 timelines of the verify-full consumers with PIPE (v533): attn8q (v16f) and attn8bq (v32f, and v16f
# with BALQ): per-CTA globaltimer stamps (start, first Q.K^T per warpgroup, loop end per warpgroup, push start, rx landed, arrived).
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v553.py").read()
lines = src.split("\n")
def find(sub, start=0, end=None):
    for i in range(start, end if end is not None else len(lines)):
        if sub in lines[i]:
            return i
    raise SystemExit("anchor not found: " + sub)
def after(i, text):
    lines[i] = lines[i] + "\n" + text

iq = find("constexpr int QPL = PQ ? 2 : 1;")
after(iq, "__constant__ long long* c_ph;   // probe44: per-CTA stamp rows [cta][64]; null = off\n"
          "#define PSTAMP(i) do { long long* _ph = c_ph; if (_ph) { long long _g; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(_g)); \\\n"
          "  _ph[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 64 + (i)] = _g; } } while (0)")
for kname, segmented in (("attn8q_kernel(Params p, int chunk) {", False), ("attn8bq_kernel(Params p, int chunk) {", True)):
    k0 = find(kname)
    k1 = find("\n".join([]) or "__global__", k0 + 1)
    it = find("const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;", k0, k1)
    after(it, "  if (tid == 0) PSTAMP(0);")
    if not segmented:
        iw = find("    wg_wait0();", it, k1)          # the first Q.K^T
        after(iw, "    if ((tid & 127) == 0 && tid < 512) PSTAMP(1 + (tid >> 7));")
        ip = find("if constexpr (PIPE) { wg_wait0(); fence_f(o); }", iw, k1)
        after(ip, "    if ((tid & 127) == 0 && tid < 512) PSTAMP(5 + (tid >> 7));")
        ic = find("    cluster_wait();", ip, k1)
        after(ic, "    if (tid == 0) PSTAMP(9);")
    else:
        iw = find("        wg_wait0();", it, k1)      # the segment's first Q.K^T
        after(iw, "        if ((tid & 127) == 0 && tid < 512 && si == 0) PSTAMP(1 + (tid >> 7));")
        ip = find("if constexpr (PIPE) { wg_wait0(); fence_f(o); }", iw, k1)
        after(ip, "        if ((tid & 127) == 0 && tid < 512) PSTAMP((si == 0 ? 5 : 12) + (tid >> 7));")
        ic = find("      cluster_wait();", ip, k1)
        after(ic, "      if (tid == 0) PSTAMP(9);")
    # default merge path: the LAST "mbar_wait(rxbar, 0);" at function scope, then arrive_last
    ia = find("arrive_last(", ic, k1)
    ir = ia
    while "  mbar_wait(rxbar, 0);" != lines[ir]:
        ir -= 1
    after(ir, "  if (tid == 0) PSTAMP(10);")
    ia = find("arrive_last(", ir, k1)
    after(ia, "  if (tid == 0) PSTAMP(11);")
src = "\n".join(lines)
def rep(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:80])
    src = src.replace(old, new)
rep("std::vector<int64_t> cluster_caps() {", "void set_ph(torch::Tensor t) { long long* q = t.numel() ? reinterpret_cast<long long*>(t.data_ptr()) : nullptr; cudaMemcpyToSymbol(c_ph, &q, sizeof(q)); }\nstd::vector<int64_t> cluster_caps() {")
rep("std::vector<int64_t> cluster_caps();\n\"\"\"", "std::vector<int64_t> cluster_caps();\nvoid set_ph(torch::Tensor t);\n\"\"\"")
rep('functions=["run", "run_lean8s", "run_lean1s", "cluster_caps"]', 'functions=["run", "run_lean8s", "run_lean1s", "cluster_caps", "set_ph"]')
rep('load_inline("muse_attn_v553"', 'load_inline("muse_attn_p44"')
body = open("/home/ubuntu/okc-work/muse_attention_decode/scratch/p44/probe44_body.py").read()
open("/home/ubuntu/okc-work/muse_attention_decode/sub_probe44.py", "w").write(src + body)
print("ok", len(src + body))
