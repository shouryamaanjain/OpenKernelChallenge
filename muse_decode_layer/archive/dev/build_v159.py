"""v159 = v156 + KV L2 prefetch for sliding layers (T <= _KVPF_MAXT): a small kernel on a side stream (forked before the
qkv GEMV, joined at the end of the layer) walks every request's window of cached keys through the page table and
prefetches the K and V rows into L2 (evict_last) while the qkv GEMV streams (it leaves DRAM bandwidth and SMs free: mk
holds 108 SMs at T = 16 / 32, sk16 72 at T <= 8). Most attention CTAs cannot start during the qkv GEMV (no room), so
their KV gathers otherwise run after it, from DRAM (d32: 16.8 MB). Knobs _KVPF_MAXT (0: off), _KVPF_GRID.
python build_v159.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v156.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v159.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v159"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep("""void cvt_bf16(torch::Tensor in, torch::Tensor out) {""",
    """// KV L2 prefetch (sliding windows): thread i walks positions i, i + stride, ... of the flattened (request, window
// position) list; 4 positions at a time so the page-table loads are independent; one prefetch per K row and V row.
__global__ void __launch_bounds__(256) kvpf_kernel(const int* __restrict__ pt, const int* __restrict__ seq,
        const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, int B, int max_pages, int window, int page_shift,
        int row_bytes) {
    const int total = B * window, stride = gridDim.x * 256;
    const int pmask = (1 << page_shift) - 1;
    for (int i0 = blockIdx.x * 256 + threadIdx.x; i0 < total; i0 += 4 * stride) {
        int pg[4], pos[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            const int i = i0 + u * stride;
            pg[u] = -1; pos[u] = 0;
            if (i < total) {
                const int b = i / window, j = i - b * window;
                const int s = __ldg(seq + b);
                const int lo = max(0, s - window + 1);
                const int p = lo + j;
                if (p < s) { pos[u] = p; pg[u] = __ldg(pt + (size_t)b * max_pages + (p >> page_shift)); }
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            if (pg[u] < 0) continue;
            const size_t row = ((size_t)pg[u] << page_shift) + (pos[u] & pmask);
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(kc + row * row_bytes));
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(vc + row * row_bytes));
        }
    }
}
void kvpf(torch::Tensor pt, torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, int64_t window, int64_t page_shift, int64_t grid) {
    const int B = (int)pt.size(0), max_pages = (int)pt.size(1);
    const int row_bytes = (int)(kc.numel() / kc.size(0));
    kvpf_kernel<<<(int)grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(pt.data_ptr<int>(), seq.data_ptr<int>(),
        (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(), B, max_pages, (int)window, (int)page_shift, row_bytes);
}

void cvt_bf16(torch::Tensor in, torch::Tensor out) {""")
rep("""void cvt_bf16(torch::Tensor in, torch::Tensor out);""",
    """void cvt_bf16(torch::Tensor in, torch::Tensor out);
void kvpf(torch::Tensor pt, torch::Tensor seq, torch::Tensor kc, torch::Tensor vc, int64_t window, int64_t page_shift, int64_t grid);""")
rep('''functions=["wgemmc", "wgemm", "wgemmw", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc", "bnd4", "bnd5", "lts_run"]''',
    '''functions=["wgemmc", "wgemm", "wgemmw", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc", "bnd4", "bnd5", "lts_run", "kvpf"]''')
# python: fork before the qkv GEMV, join at the end
rep("\ndef kernel_fn(data, st):\n",
    "\n_KVPF_MAXT = 32   # sliding layers with T <= this: KV rows of the window prefetched into L2 during the qkv GEMV (0: off)\n"
    "_KVPF_GRID = 48\n_KVPF_STREAM = [None]\n\ndef kernel_fn(data, st):\n")
old = '''    nctr = B * 2 * Ca                         # attention counters (per request, kv head, cluster CTA)'''
new = '''    nctr = B * 2 * Ca                         # attention counters (per request, kv head, cluster CTA)
    kvpf_side = None
    if window and T <= _KVPF_MAXT and ps.bit_length() - 1 >= 0:
        if _KVPF_STREAM[0] is None:
            _KVPF_STREAM[0] = torch.cuda.Stream(device=dev)
        kvpf_side = _KVPF_STREAM[0]
        kvpf_side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(kvpf_side):
            ext.kvpf(data["page_table"], data["seq_lens"], data["k_cache"], data["v_cache"], window, ps.bit_length() - 1, _KVPF_GRID)'''
rep(old, new)
old = '''    return hid, s2, ids'''
new = '''    if kvpf_side is not None:
        torch.cuda.current_stream().wait_stream(kvpf_side)
    return hid, s2, ids'''
rep(old, new)
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
