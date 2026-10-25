"""dev/probe1.py = sub_v37 + an H200 measurement probe run from prepare(): standalone cold-L2 graph timings of the dense
GEMV kernels (wgemm SS / wgemmc compressed) over stage counts, T and matrices, plus a pure TMA streaming baseline.
Prints a compact table to the run log (check run only)."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v37.py", "/home/ubuntu/okc-work/muse_decode_layer/dev/probe1.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


for a in ("", "_attn", "_moe"):
    s = s.replace(f'"muse_layer_v37{a}"', f'"muse_layer_p1{a}"')
# runtime stage selection
sub1("""    if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);""",
"""    if (TN == 8 && g_ss == 4) wgemm_launch<8, 4>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 8 && g_ss == 8) wgemm_launch<8, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 8 && g_ss == 10) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 32 && g_ss == 4) wgemm_launch<32, 4>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 32 && g_ss == 8) wgemm_launch<32, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 32 && g_ss == 10) wgemm_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);""")
sub1("""    if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);""",
"""    if (TN == 8 && g_sc == 6) wgemmc_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 8 && g_sc == 8) wgemmc_launch<8, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 8 && g_sc == 12) wgemmc_launch<8, 12>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 32 && g_sc == 6) wgemmc_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 32 && g_sc == 8) wgemmc_launch<32, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 32 && g_sc == 12) wgemmc_launch<32, 12>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);""")
PROBE_CU = r'''
static int g_ss = 6, g_sc = 10;
void set_stages(int64_t ss, int64_t sc) { g_ss = (int)ss; g_sc = (int)sc; }
// pure streaming probe: one producer thread, S stages of CH bytes, 8 consumer warps touch each stage
__global__ void __launch_bounds__(288, 1) probe_stream_kernel(const unsigned char* __restrict__ src, long per_cta, int ch, int S, int* sink) {
    extern __shared__ __align__(128) unsigned char smem[];
    uint64_t* full = (uint64_t*)(smem + (size_t)S * ch);
    uint64_t* empty = full + S;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned char* base = src + per_cta * blockIdx.x;
    const long n = per_cta / ch;
    if (threadIdx.x == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 8); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (lane == 0) {
            for (long i = 0; i < n; i++) {
                const int slot = i % S;
                if (i >= S) mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
                mbar_expect_tx(smem_u32(&full[slot]), ch);
                bulk_g2s(smem_u32(smem + slot * ch), base + i * ch, ch, smem_u32(&full[slot]));
            }
        }
        return;
    }
    int acc = 0;
    for (long i = 0; i < n; i++) {
        const int slot = i % S;
        mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
        acc += smem[slot * ch + warp * 128 + lane * 4];
        __syncwarp();
        if (lane == 0) mbar_arrive_cta(smem_u32(&empty[slot]));
    }
    if (acc == 0x7fffffff) sink[0] = acc;
}
void probe_stream(torch::Tensor buf, int64_t per_cta, int64_t ch, int64_t S, torch::Tensor sink) {
    size_t sm = (size_t)S * ch + 2 * S * 8;
    cudaFuncSetAttribute(probe_stream_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    probe_stream_kernel<<<132, 288, sm, at::cuda::getCurrentCUDAStream()>>>((const unsigned char*)buf.data_ptr(), per_cta, (int)ch, (int)S, sink.data_ptr<int>());
}
'''
# insert the globals before wgemm host functions: put right after make_map_rows definition
anchor = "template <int TN, int S>\nstatic void wgemm_launch("
sub1(anchor, PROBE_CU + anchor)
sub1('CPP_SRC = """\n', 'CPP_SRC = """\nvoid set_stages(int64_t ss, int64_t sc);\nvoid probe_stream(torch::Tensor buf, int64_t per_cta, int64_t ch, int64_t S, torch::Tensor sink);\n')
sub1('"wgemmc", "wgemm", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc"]', '"wgemmc", "wgemm", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc", "set_stages", "probe_stream"]')
PROBE_PY = r'''

def _probe(weights, st):
    import statistics
    ext = _load()
    dev = weights["qkv_gate"].device
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    def timeg(g, reps=40):
        ts = []
        for _ in range(reps):
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
        return statistics.median(ts)
    def graph(fn):
        fn(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        return g
    x0 = torch.zeros(1, device=dev)
    fixed = timeg(graph(lambda: x0.add_(1)), 60)
    out = [f"PROBE fixed {fixed:.1f}"]
    # streaming baseline
    buf = torch.zeros(80 << 20, dtype=torch.uint8, device=dev)
    sink = torch.zeros(1, dtype=torch.int32, device=dev)
    for mb in (16.8, 37.7, 67.1):
        for ch, S in ((16384, 6), (16384, 10), (32768, 6)):
            per = int(mb * 1e6 / 132) // ch * ch
            t = timeg(graph(lambda: ext.probe_stream(buf, per, ch, S, sink))) - fixed
            out.append(f"STREAM {mb:5.1f}MB ch{ch // 1024}K S{S}: {t:6.1f} us {per * 132 / 1e6 / t:5.2f} TB/s")
    router = weights["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
    mats = {"qkv": (st["qkv_c"], None), "pr": (st["pr_c"], None), "o": (None, st["o_t"]), "unp": (None, st["unpooler_t"])}
    shapes = {"qkv": (2304, 8192), "pr": (4608, 8192), "o": (8192, 1024), "unp": (8192, 4096)}
    nz = torch.empty(0, device=dev)
    for name, (ct, tt) in mats.items():
        N, K = shapes[name]
        for T in (1, 32):
            x = torch.randn(T, K, device=dev).to(torch.bfloat16)
            o = torch.zeros(T, N, device=dev)
            row = []
            if tt is not None:
                for S in (4, 6, 8, 10):
                    ext.set_stages(S, 10)
                    t = timeg(graph(lambda: ext.wgemm(tt, x, o, o, N, N, 1, nz, 6))) - fixed
                    row.append(f"ss{S} {t:5.1f}")
            if ct is not None:
                for S in (6, 8, 10, 12):
                    ext.set_stages(6, S)
                    t = timeg(graph(lambda: ext.wgemmc(*ct, x, o, o, N, N, 1, nz, 10))) - fixed
                    row.append(f"c{S} {t:5.1f}")
            out.append(f"GEMV {name} T={T}: " + " ".join(row))
    ext.set_stages(6, 10)
    print("\n".join(out), flush=True)
'''
sub1("\n\ndef _unpermute_quads(xp, out):", PROBE_PY + "\n\ndef _unpermute_quads(xp, out):")
sub1("    torch.cuda.synchronize()\n    return st\n", "    torch.cuda.synchronize()\n    _probe(weights, st)\n    return st\n")
open(OUT, "w").write(s)
print("wrote", OUT)
