# UPF feasibility: prefetch an 8.4 MB buffer U into L2 (several instruction forms, evict_last), then stream 113 MB with
# evict_first TMA loads (like moe8's experts), then read U with TMA (like the z-mode unpooler). Read time vs cold / warm.
import sys, torch, statistics
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev/l2")
from torch.utils.cpp_extension import load_inline
src = open("/work/muse_decode_layer/dev/l2/l2keep3.py").read()
src = src[src.index('src = r"""') + 10:src.index('"""\next = load_inline')]
src += r"""
__global__ void kpf4(const char* __restrict__ p, long bpc, int mode) {
    const char* base = p + (size_t)blockIdx.x * bpc;
    uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    if (mode == 1) {        // prefetch.global.L2::evict_last per 32-byte sector, all threads
        for (long off = threadIdx.x * 32L; off < bpc; off += blockDim.x * 32L)
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(base + off));
    } else if (mode == 2) { // per 128-byte line
        for (long off = threadIdx.x * 128L; off < bpc; off += blockDim.x * 128L)
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(base + off));
    } else if (mode == 3) { // TMA bulk prefetch with an evict_last cache hint, 4 KB pieces, thread 0
        if (threadIdx.x == 0)
            for (long off = 0; off < bpc; off += 4096)
                asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"(base + off), "r"(4096), "l"(pol) : "memory");
    } else if (mode == 4) { // real loads with evict_last, one 4-byte load per sector
        unsigned acc = 0;
        for (long off = threadIdx.x * 32L; off < bpc; off += blockDim.x * 32L) {
            unsigned v; asm volatile("ld.global.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(base + off), "l"(pol)); acc += v; }
        if (acc == 0x12345678u) ((unsigned*)p)[0] = acc;
    }
}
void run_pf4(torch::Tensor p, long bpc, int64_t mode) { kpf4<<<132, 64, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)p.data_ptr(), bpc, (int)mode); }
"""
ext = load_inline("l2pf4", cpp_sources="void run_write(torch::Tensor p, int64_t mode); void run_stream(torch::Tensor p, long bpc, int64_t hint); void set_apw(torch::Tensor w, int64_t on); void run_read(torch::Tensor p, torch::Tensor out); void run_read_tma(torch::Tensor p); torch::Tensor times(); void run_pf4(torch::Tensor p, long bpc, int64_t mode);",
                  cuda_sources=src, functions=["run_stream", "run_read_tma", "times", "run_pf4"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
def span():
    t = ext.times().view(132, 2).double(); return ((t[:, 1].max() - t[:, 0].min()) / 1e3).item()
U = torch.ones((132 * 16384 * 4 // 4,), dtype=torch.float32, device="cuda")   # 8.65 MB (run_read_tma assumes float)
big = torch.randint(0, 255, (132 * 16384 * 52,), dtype=torch.uint8, device="cuda")   # 112 MB
flushb = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
ubpc = U.numel() * 4 // 132
import fcntl
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
for name, mode, stream in (("cold", 0, 1), ("ld evict_last", 4, 1), ("ld evict_last THEN FLUSH", 14, 0), ("warm THEN FLUSH", 19, 0)):
    ts = []
    for r in range(15):
        flushb.sum(); torch.cuda.synchronize()
        if mode == 9 or mode == 19:
            ext.run_read_tma(U)
        elif mode:
            ext.run_pf4(U, ubpc, mode % 10)
        if mode >= 10:
            torch.cuda.synchronize(); flushb.sum(); torch.cuda.synchronize()
        if stream:
            ext.run_stream(big, big.numel() // 132, 1)
        torch.cuda.synchronize()
        ext.run_read_tma(U); torch.cuda.synchronize()
        ts.append(span())
    print(f"{name:24s} U read {statistics.median(ts):6.2f} us", flush=True)
