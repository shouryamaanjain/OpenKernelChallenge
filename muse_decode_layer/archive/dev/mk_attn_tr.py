"""Trace build of a submission's q_len-1 attention kernel: per-CTA globaltimer stamps (+ ext attn_trace())."""
import sys
src = open(sys.argv[1]).read()
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (old[:100], src.count(old))
    src = src.replace(old, new)
rep("""template <int L>
__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p, int chunk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may start prefetching weights""",
"""__device__ unsigned long long g_attr[2048 * 8];
__device__ __forceinline__ unsigned long long gtime_() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define ATR(i) do { if (threadIdx.x == 0) g_attr[(blockIdx.y * gridDim.x + blockIdx.x) * 8 + (i)] = gtime_(); } while (0)
template <int L>
__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p, int chunk) {
  ATR(0);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may start prefetching weights""")
rep("""  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  for (int k = tid; k < (NQ + NKV) * 8; k += NTHR) {""",
"""  ATR(1);
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  ATR(2);
  for (int k = tid; k < (NQ + NKV) * 8; k += NTHR) {""")
rep("""  cp_wait<0>();
  __syncthreads();
  #pragma unroll 1
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += NTHR / 4) {""",
"""  cp_wait<0>();
  __syncthreads();
  ATR(3);
  #pragma unroll 1
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += NTHR / 4) {""")
rep("""  // ---- 3. main loop over the keys [p0, p1)
  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {""", """  // ---- 3. main loop over the keys [p0, p1)
  ATR(4);
  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {""")
rep("""  // ---- 4. push this warp's partial rows to the CTAs that merge them
  cluster_wait();""", """  // ---- 4. push this warp's partial rows to the CTAs that merge them
  ATR(5);
  cluster_wait();""")
rep("""  mbar_wait(smem_u32(rxbar), 0);
  const int d4 = tid & 15, g16 = tid >> 4;
  const int R = nmine >= 8 ? 8 : (nmine >= 4 ? 4 : (nmine >= 2 ? 2 : 1)), GP = 8 / R;
  float* scr = reinterpret_cast<float*>(tiles);   // [8][16][8]""", """  mbar_wait(smem_u32(rxbar), 0);
  ATR(6);
  const int d4 = tid & 15, g16 = tid >> 4;
  const int R = nmine >= 8 ? 8 : (nmine >= 4 ? 4 : (nmine >= 2 ? 2 : 1)), GP = 8 / R;
  float* scr = reinterpret_cast<float*>(tiles);   // [8][16][8]""")
# end stamp: the K == 1 return after the merge loop of attn_kernel (first occurrence after ATR(6))
i6 = src.index("ATR(6);")
j = src.index("  if (p.K == 1) return;", i6)
src = src[:j] + "  ATR(7);\n" + src[j:]
src = src.replace("""void attn_run(torch::Tensor qkv, torch::Tensor seq_lens,""", """torch::Tensor attn_trace() {
  auto t = torch::empty({2048 * 8}, torch::dtype(torch::kInt64));
  cudaMemcpyFromSymbol(t.data_ptr(), g_attr, sizeof(g_attr));
  return t;
}
void attn_run(torch::Tensor qkv, torch::Tensor seq_lens,""", 1)
rep('''functions=["attn_run"]''', '''functions=["attn_run", "attn_trace"]''')
i = src.index('ATTN_CPP = """')
src = src[:i] + src[i:].replace('ATTN_CPP = """', 'ATTN_CPP = """\ntorch::Tensor attn_trace();', 1)
src = src.replace("muse_layer_v85", "muse_layer_v85tr")
open(sys.argv[2], "w").write(src)
print("ok")
