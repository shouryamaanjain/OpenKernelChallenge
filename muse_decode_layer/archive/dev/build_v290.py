"""v290 = v289 + kvwarm: a small PDL kernel between the qkv GEMV and the attention that loads one 4-byte word per
32-B sector of the attended keys' K and V lines into L2 while the qkv GEMV streams (for shapes whose attention CTAs
cannot start beside the qkv: d32 sliding (mk qkv, 224 KB smem), one-request full layers (d1 f / v1 f: 20.5 MB of KV)).
It triggers its dependents at entry (the attention launches as early as before) and executes griddepcontrol.wait
last, so the attention's wait still covers the qkv GEMV. Knob _KVW: set of (batch, q_len, 's' | 'f') shapes.
usage: python dev/build_v290.py   (reads sub_v289.py, writes sub_v290.py)"""
SRC, OUT = "sub_v289.py", "sub_v290.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


KERNEL = r'''
// v290: warm the attended KV lines into L2 while the qkv GEMV streams (one 4-byte load per 32-B sector, K and V).
// Thread k handles cached tokens 2k, 2k + 1 of the flattened (request, newest-first position) list: page-table loads
// first, then all 16 sector loads, then one use (keeps every load in flight; nothing is written).
__global__ void __launch_bounds__(256) kvwarm_kernel(const int* __restrict__ pt, const int* __restrict__ lens, int B, int max_pages,
                                                     int ps_shift, int span, const unsigned char* __restrict__ kc,
                                                     const unsigned char* __restrict__ vc, unsigned* __restrict__ sink) {
    PDL_TRIGGER();   // the attention launches right away (it waits for this kernel, which waits for the qkv GEMV)
    const long ntok = (long)B * span;
    const long nth = (long)gridDim.x * blockDim.x;
    unsigned acc = 0;
    for (long tp = ((long)blockIdx.x * blockDim.x + threadIdx.x) * 2; tp < ntok; tp += nth * 2) {
        size_t line[2];
        bool ok[2];
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            const long t = tp + u;
            const int b = (int)(t / span), j = (int)(t - (long)b * span);
            const int len = t < ntok ? __ldg(lens + b) : 0;
            const int pos = len - 1 - j;
            ok[u] = t < ntok && pos >= 0;
            const int page = ok[u] ? __ldg(pt + (size_t)b * max_pages + (pos >> ps_shift)) : 0;
            ok[u] = ok[u] && page >= 0;
            line[u] = ((size_t)(ok[u] ? page : 0) << ps_shift) + (pos & ((1 << ps_shift) - 1));
        }
        unsigned v[16];
        #pragma unroll
        for (int u = 0; u < 2; u++)
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                v[8 * u + q] = 0u;
                if (ok[u]) {
                    const unsigned char* a = (q < 4 ? kc : vc) + line[u] * 128 + (q & 3) * 32;
                    asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v[8 * u + q]) : "l"(a));
                }
            }
        #pragma unroll
        for (int q = 0; q < 16; q++) acc ^= v[q];
    }
    if (acc == 0x9E3779B9u) sink[threadIdx.x & 255] = acc;   // practically never: keeps the loads
    PDL_WAIT();
}
void kvwarm(torch::Tensor pt, torch::Tensor lens, int64_t ps_shift, int64_t span, torch::Tensor kc, torch::Tensor vc,
            torch::Tensor sink, int64_t grid) {
    const int B = (int)pt.size(0), max_pages = (int)pt.size(1);
    launch_pdl(kvwarm_kernel, dim3((unsigned)grid), dim3(256), 0, at::cuda::getCurrentCUDAStream(), (const int*)pt.data_ptr<int>(),
               (const int*)lens.data_ptr<int>(), B, max_pages, (int)ps_shift, (int)span,
               (const unsigned char*)kc.data_ptr(), (const unsigned char*)vc.data_ptr(), (unsigned*)sink.data_ptr<int>());
}
'''
# CUDA source: append the kernel before the end of CUDA_SRC
i0 = s.index('CUDA_SRC = r"""')
i1 = s.index('"""', i0 + len('CUDA_SRC = r"""'))
s = s[:i1] + KERNEL + s[i1:]
rep("int64_t lc_edge(int64_t arm);\n",
    "int64_t lc_edge(int64_t arm);\nvoid kvwarm(torch::Tensor pt, torch::Tensor lens, int64_t ps_shift, int64_t span, torch::Tensor kc, torch::Tensor vc,\n"
    "            torch::Tensor sink, int64_t grid);\n")
rep('"lts_run", "lts_enum", "lts_expand", "lc_edge", "wgemmz", "bnd4z"]',
    '"lts_run", "lts_enum", "lts_expand", "lc_edge", "wgemmz", "bnd4z", "kvwarm"]')
# module name bump (the main module's source changed)
rep('_ext = load_inline("muse_layer_v287", ', '_ext = load_inline("muse_layer_v290", ')

# python: knob + launch between the qkv GEMV and the attention
rep("_A_LTRIG = 2   #", "_KVW = {(32, 1, 's'), (1, 1, 'f'), (1, 8, 'f')}   # v290: (batch, q_len, sliding/full) shapes with the KV L2 warmer\n_A_LTRIG = 2   #")
old_call = """    gpart = _gpart(st, max(1, B * Ka * L * 16 * 68 if Ka > 1 else 1), dev)"""
new_call = """    if (B, L, "s" if window else "f") in _KVW and T <= GEMV_MAX_T:   # v290: warm the attended KV into L2 during the qkv GEMV
        _kvs = st.get("kvw_sink")
        if _kvs is None:
            _kvs = st["kvw_sink"] = torch.zeros(256, dtype=torch.int32, device=dev)
        ext.kvwarm(data["page_table"], data["seq_lens"], ps.bit_length() - 1, (window if window else max_pages * ps),
                   data["k_cache"], data["v_cache"], _kvs, _KVW_GRID)
    gpart = _gpart(st, max(1, B * Ka * L * 16 * 68 if Ka > 1 else 1), dev)"""
rep(old_call, new_call)
rep("_KVW = {", "_KVW_GRID = 132   # v290: warmer CTAs (one per SM beside the qkv GEMV)\n_KVW = {")
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
