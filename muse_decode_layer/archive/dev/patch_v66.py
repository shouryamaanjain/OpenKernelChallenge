"""sub_v66 = sub_v63 + for T > 32 on sliding layers the attention kernel (latency-bound there) prefetches the o-proj
weights into L2 (cp.async.bulk.prefetch.L2, each CTA a share), so the following cuBLAS o-proj reads them from L2."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v63.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v66.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("""  const float* qkvf;   // fp32 qkv (qf = 1): rounded to bf16 while staging into shared memory
  int qf;""", """  const float* qkvf;   // fp32 qkv (qf = 1): rounded to bf16 while staging into shared memory
  int qf;
  const char* l2pf;    // optional: bytes to prefetch into L2 (split over the grid's CTAs), e.g. the next GEMM's weights
  long long l2pf_bytes;""")
PF = """  if (p.l2pf != nullptr && threadIdx.x == 0) {   // the next GEMM's weights into L2 (this CTA's share)
    const long long nct = (long long)gridDim.x * gridDim.y;
    const long long cid = (long long)blockIdx.y * gridDim.x + blockIdx.x;
    const long long per = ((p.l2pf_bytes + nct - 1) / nct + 15) / 16 * 16;
    const long long b0 = cid * per, b1 = b0 + per < p.l2pf_bytes ? b0 + per : p.l2pf_bytes;
    for (long long o = b0; o < b1; o += 65536) {
      const long long n = b1 - o < 65536 ? b1 - o : 65536;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.l2pf + o), "r"((unsigned)n) : "memory");
    }
  }
"""
rep("""__global__ void __launch_bounds__(H_NT, OCC) attn8h_kernel(Params p, int chunk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may start prefetching weights
""", """__global__ void __launch_bounds__(H_NT, OCC) attn8h_kernel(Params p, int chunk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may start prefetching weights
""" + PF)
# host: attn_run gets the prefetch range
rep("""         int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {
  Params p;""", """         int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor l2pf) {
  Params p;
  p.l2pf = l2pf.numel() > 0 ? reinterpret_cast<const char*>(l2pf.data_ptr()) : nullptr;
  p.l2pf_bytes = (long long)l2pf.numel() * l2pf.element_size();""")
rep("""         int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale);
\"\"\"""", """         int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor l2pf);
\"\"\"""")
rep("""                         (1 if (window and B <= 2) else 0) | (2 if occ8 == 1 else 0), cfg["sm_scale"] * cfg["qk_scale_factor"])""",
    """                         (1 if (window and B <= 2) else 0) | (2 if occ8 == 1 else 0), cfg["sm_scale"] * cfg["qk_scale_factor"],
                         st["o"] if (T > GEMV_MAX_T and window and _L2PF) else _NOZERO[0])""")
rep("_NOZERO = [None]\n", "_NOZERO = [None]\n_L2PF = int(os.environ.get(\"MUSE_L2PF\", \"1\"))\n", 1)
for a, b in (('"muse_layer_v63"', '"muse_layer_v66"'), ('"muse_layer_v63_attn"', '"muse_layer_v66_attn"'),
             ('"muse_layer_v63_moe"', '"muse_layer_v66_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
