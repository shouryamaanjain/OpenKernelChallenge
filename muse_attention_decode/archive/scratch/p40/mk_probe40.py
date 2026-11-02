# probe40 (check-only): H200 phase timelines of attn8ys (verify16 / verify32 sliding) and attn8y (verify1 full) via globaltimer
# stamps (one thread per point) into a buffer named by a __constant__ pointer; kernel_fn = v499 behaviour otherwise.
import re
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v499.py").read()
def rep_in(region_start, region_end_pat, old, new, cnt=1):
    global src
    i0 = src.index(region_start); i1 = src.index(region_end_pat, i0)
    seg = src[i0:i1]
    n = seg.count(old)
    assert n == cnt, (n, old[:90])
    src = src[:i0] + seg.replace(old, new) + src[i1:]
def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:90])
    src = src.replace(old, new)
rep("constexpr int QPL = PQ ? 2 : 1;   // query planes in shared memory",
    """constexpr int QPL = PQ ? 2 : 1;   // query planes in shared memory
__constant__ long long* c_ph;   // probe40: per-CTA stamp rows [cta][64] (globaltimer ns); null = off
#define PSTAMP(i) do { long long* _ph = c_ph; if (_ph) { long long _g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_g)); \\
  _ph[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 64 + (i)] = _g; } } while (0)""")
YS0 = "__global__ void __launch_bounds__(512, 1) attn8ys_kernel(Params p, int chunk) {"
Y0 = "__global__ void __launch_bounds__(512, 1) attn8y_kernel(Params p, int chunk) {"
END = "\n}\n"
for k0, full in ((YS0, False), (Y0, True)):
    rep_in(k0, END, "  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;\n",
           "  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;\n  if (tid == 0) PSTAMP(0);\n")
    rep_in(k0, END, "    named_bar(7, 384);   // every tile consumed: the ring is free\n",
           "    if ((tid & 127) == 0) PSTAMP(5 + (tid >> 7));\n    named_bar(7, 384);   // every tile consumed: the ring is free\n")
    rep_in(k0, END, "  if (!(tid < 128)) cluster_wait();   // the pushing consumers waited before their pushes\n  mbar_wait(rxbar, 0);\n",
           "  if (tid == 0) PSTAMP(9);\n  if (!(tid < 128)) cluster_wait();   // the pushing consumers waited before their pushes\n  mbar_wait(rxbar, 0);\n  if (tid == 0) PSTAMP(10);\n")
# first QK per consumer warpgroup (attn8ys: issue_qk(w); wg_commit(); wg_wait0(); right before the loop)
rep_in(YS0, END, "    issue_qk(w);\n    wg_commit();\n    wg_wait0();\n", "    issue_qk(w);\n    wg_commit();\n    wg_wait0();\n    if ((tid & 127) == 0) PSTAMP(2 + w);\n")
rep_in(YS0, END, "  if (Kp == 1) return;\n", "  if (tid == 0) PSTAMP(11);\n  if (Kp == 1) return;\n")
# attn8ys: prologue gathers issued (gatherer thread 384) and consumers past the prologue barrier (thread 0)
rep_in(YS0, END, """    for (int tl = 0; tl < GWPD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GSW));
    }
""", """    for (int tl = 0; tl < GWPD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GSW));
    }
    if (tid == 384) PSTAMP(14);
""")
rep_in(YS0, END, """  fence_async_smem();
  __syncthreads();

  const int safe_lo = s + L - window;""", """  fence_async_smem();
  __syncthreads();
  if (tid == 0) PSTAMP(15);

  const int safe_lo = s + L - window;""")
# attn8ys: length known (thread 384), first tiles' entries landed (thread 384)
rep_in(YS0, END, "  const int s = __ldg(p.seq_lens + b);\n", "  const int s = __ldg(p.seq_lens + b);\n  if (tid == 384 && s != -12345) PSTAMP(16);\n")
rep_in(YS0, END, """    cp_wait<1>();
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // the first tiles' entries landed in every producer thread
""", """    cp_wait<1>();
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // the first tiles' entries landed in every producer thread
    if (tid == 384) PSTAMP(17);
""")
# attn8y: first QK, merge end, arrive, finalize
rep_in(Y0, END, "    issue_qk(w, false);\n    wg_commit();\n    wg_wait0();\n", "    issue_qk(w, false);\n    wg_commit();\n    wg_wait0();\n    if ((tid & 127) == 0) PSTAMP(2 + w);\n")
rep_in(Y0, END, "  __syncthreads();\n  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);\n  __syncthreads();\n  if (s_flag[0] == 0) return;\n",
       "  if (tid == 0) PSTAMP(11);\n  __syncthreads();\n  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);\n  __syncthreads();\n  if (tid == 0) PSTAMP(12);\n  if (s_flag[0] == 0) return;\n")
i0 = src.index(Y0); i1 = src.index(END, i0)
src = src[:i1] + "\n  if (tid == 0) PSTAMP(13);" + src[i1:]
# host: set_ph
rep("std::vector<int64_t> cluster_caps() {", """void set_ph(torch::Tensor t) { long long* q = t.numel() ? reinterpret_cast<long long*>(t.data_ptr()) : nullptr; cudaMemcpyToSymbol(c_ph, &q, sizeof(q)); }
std::vector<int64_t> cluster_caps() {""")
rep("std::vector<int64_t> cluster_caps();\n\"\"\"", "std::vector<int64_t> cluster_caps();\nvoid set_ph(torch::Tensor t);\n\"\"\"")
rep('functions=["run", "run_lean8s", "run_lean1s", "cluster_caps"]', 'functions=["run", "run_lean8s", "run_lean1s", "cluster_caps", "set_ph"]')
rep('load_inline("muse_attn_v499"', 'load_inline("muse_attn_p40"')
body = open("/home/ubuntu/okc-work/muse_attention_decode/scratch/p40/probe40_body.py").read()
src = src + body
open("/home/ubuntu/okc-work/muse_attention_decode/sub_probe40.py", "w").write(src)
print("ok", len(src))
