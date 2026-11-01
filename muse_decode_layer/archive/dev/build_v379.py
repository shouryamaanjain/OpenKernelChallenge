"""v379 = v376 + SPF: at 32 < T <= 528 a side-stream kernel (graph fork at kernel_fn's start, join before the first
boundary) touches every 32-byte sector of the input residual stream with an L2 EVICT_LAST load while the qkv GEMM runs
(compute-bound at T 256), so the first boundary's stream-row loads (8 MB at T 256: ~2.4 of bnd7's 9.5 us on the H100)
hit L2. Knob _SPF.
usage: python3 dev/build_v379.py sub_v376.py sub_v379.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rp("""int g_lc_pending = 0;
int64_t lc_edge(int64_t arm) {""", """// v379: touch every 32-byte sector of a tensor with an L2 EVICT_LAST load (side-stream stream-row prefetch)
__global__ void __launch_bounds__(256) l2warm_kernel(const float* __restrict__ p, int n32) {
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n32; i += gridDim.x * 256) {
    float v;
    asm volatile("ld.global.L2::cache_hint.b32 %0, [%1], %2;" : "=f"(v) : "l"(p + (size_t)i * 8), "l"(0x14F0000000000000ull) : "memory");
  }
}
void l2warm(torch::Tensor t, int64_t nblk) {
  const int n32 = (int)(t.numel() * t.element_size() / 32);
  l2warm_kernel<<<(unsigned)nblk, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const float*)t.data_ptr(), n32);
}
int g_lc_pending = 0;
int64_t lc_edge(int64_t arm) {""")
rp("""int64_t lc_edge(int64_t arm);""", """int64_t lc_edge(int64_t arm);
void l2warm(torch::Tensor t, int64_t nblk);""")
rp('''"lc_edge", "wgemmz", "bnd4z", "lts_words", "lts_heur"]''', '''"lc_edge", "wgemmz", "bnd4z", "lts_words", "lts_heur", "l2warm"]''')
s = s.replace('load_inline("muse_layer_v376"', 'load_inline("muse_layer_v379"', 1)
rp("""    if _NOZERO[0] is None:
        _NOZERO[0] = torch.empty(0, device=dev, dtype=torch.float32)
    nf = 1024 if T <= 8 else HIDDEN""", """    if _NOZERO[0] is None:
        _NOZERO[0] = torch.empty(0, device=dev, dtype=torch.float32)
    spf = bool(_SPF and GEMV_MAX_T < T <= 528 and "spf_stream" in st)   # v379: stream rows into L2 beside the qkv GEMM
    if spf:
        cur_s = torch.cuda.current_stream()
        st["spf_stream"].wait_stream(cur_s)
        with torch.cuda.stream(st["spf_stream"]):
            ext.l2warm(data["stream"], 132)
    nf = 1024 if T <= 8 else HIDDEN""")
rp("""    elif _BND5 and T <= 528:
        if _LCE:
            ext.lc_edge(1)   # bnd5 right after the o-proj GEMM""", """    elif _BND5 and T <= 528:
        if spf:
            cur_s.wait_stream(st["spf_stream"])   # v379: join (the prefetch kernel ended long ago)
        if _LCE:
            ext.lc_edge(1)   # bnd5 right after the o-proj GEMM""")
rp("""    st["nozb"] = torch.zeros(4, device=dev, dtype=torch.float32)""", """    st["nozb"] = torch.zeros(4, device=dev, dtype=torch.float32)
    if _SPF:
        st["spf_stream"] = torch.cuda.Stream(device=dev)   # v379""")
i = s.index("\n_S1EL = int(")
s = s[:i] + '\n_SPF = int(os.environ.get("MUSE_SPF", "1"))   # v379: side-stream L2 prefetch of the stream rows at 32 < T <= 528' + s[i:]
open(out, "w").write(s)
print("wrote", out, len(s))
