"""Does the store width used to WRITE a buffer change how fast another SM can READ it right after (same L2 state)?
Writer variants fill an N-byte buffer completely: w2 = one bf16 (2 B) per thread-store, scattered like an epilogue
(thread t of a warp writes column t of 32 consecutive rows), w16 = 16-B vector stores, w2c = 2-B stores but coalesced
(a warp writes 64 consecutive bytes). Reader: one warp per CTA on a few CTAs, a dependent chain of 16-B loads over
the buffer (one per 128-B line, pseudo-random line order) -> ns per load; plus a bulk read (all CTAs, all lines) time.
usage: python bench/stwidth.py [MB]"""
import sys, torch, statistics
from torch.utils.cpp_extension import load_inline
MB = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
src = r'''
#include <cstdint>
// w2: scattered 2-byte stores. Layout: rows of 4096 bf16 (8 KB). Each warp handles 32 rows x 64 columns:
// lane l writes rows (r0 + l), columns c0 .. c0+63 one bf16 at a time (stride 8 KB between lanes: uncoalesced)
__global__ void w2(unsigned short* b, int rows) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  const int nwc = 4096 / 64, nwr = rows / 32;
  if (warp >= nwc * nwr) return;
  const int r = (warp / nwc) * 32 + lane, c0 = (warp % nwc) * 64;
  for (int c = 0; c < 64; ++c) b[(size_t)r * 4096 + c0 + c] = (unsigned short)(r * 7 + c);
}
// w2c: 2-byte stores, coalesced (lane l writes column c0 + l of row r: 64 contiguous bytes per warp instruction)
__global__ void w2c(unsigned short* b, int rows) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  const int nwc = 4096 / 64, nwr = rows / 32;
  if (warp >= nwc * nwr) return;
  const int r0 = (warp / nwc) * 32, c0 = (warp % nwc) * 64;
  for (int rr = 0; rr < 32; ++rr)
    for (int h = 0; h < 2; ++h) b[(size_t)(r0 + rr) * 4096 + c0 + h * 32 + lane] = (unsigned short)(rr + h);
}
// w16: 16-byte stores (lane l writes 16 B of row r: 512 contiguous bytes per warp instruction)
__global__ void w16(unsigned short* b, int rows) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  const int nwc = 4096 / 64, nwr = rows / 32;
  if (warp >= nwc * nwr) return;
  const int r0 = (warp / nwc) * 32, c0 = (warp % nwc) * 64;
  for (int rr = 0; rr < 32; ++rr)
    if (lane < 8) *reinterpret_cast<uint4*>(b + (size_t)(r0 + rr) * 4096 + c0 + lane * 8) = make_uint4(rr, lane, 1, 2);
}
// dependent-chain reader: one warp (lane 0 active), visits nl lines in the order given by perm, returns cycles
__global__ void rchain(const unsigned short* b, const int* perm, int nl, int64_t* out, unsigned* sink) {
  if (threadIdx.x != 0) return;
  unsigned acc = 0; int idx = 0;
  long long t0 = clock64();
  for (int i = 0; i < nl; ++i) {
    const uint4 v = __ldcg(reinterpret_cast<const uint4*>(b + (size_t)perm[(idx + i) % nl] * 64) );
    acc += v.x; idx += (v.x == 0xFFFFFFFFu) ? 1 : 0;  // a real dependency through v (never taken)
  }
  long long t1 = clock64();
  out[blockIdx.x] = t1 - t0; sink[blockIdx.x] = acc;
}
// bulk reader: every thread reads 16-B chunks grid-stride
__global__ void rbulk(const uint4* b, size_t n, unsigned* sink) {
  unsigned acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) acc += __ldcg(b + i).x;
  if (acc == 0x12345678u) sink[0] = acc;
}
void run_w(int kind, torch::Tensor b, int rows) {
  const int nw = (4096 / 64) * (rows / 32), thr = 256, blocks = (nw * 32 + thr - 1) / thr;
  auto p = reinterpret_cast<unsigned short*>(b.data_ptr());
  if (kind == 0) w2<<<blocks, thr>>>(p, rows); else if (kind == 1) w2c<<<blocks, thr>>>(p, rows); else w16<<<blocks, thr>>>(p, rows);
}
void run_rchain(torch::Tensor b, torch::Tensor perm, int nl, torch::Tensor out, torch::Tensor sink, int nb) {
  rchain<<<nb, 32>>>(reinterpret_cast<const unsigned short*>(b.data_ptr()), perm.data_ptr<int>(), nl, out.data_ptr<int64_t>(), reinterpret_cast<unsigned*>(sink.data_ptr<int>()));
}
void run_rbulk(torch::Tensor b, torch::Tensor sink) {
  rbulk<<<132 * 4, 256>>>(reinterpret_cast<const uint4*>(b.data_ptr()), (size_t)b.numel() * 2 / 16, reinterpret_cast<unsigned*>(sink.data_ptr<int>()));
}
'''
cpp = "void run_w(int, torch::Tensor, int); void run_rchain(torch::Tensor, torch::Tensor, int, torch::Tensor, torch::Tensor, int); void run_rbulk(torch::Tensor, torch::Tensor);"
m = load_inline("stwidth_b3", cpp_sources=cpp, cuda_sources=src, functions=["run_w", "run_rchain", "run_rbulk"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
rows = int(MB * (1 << 20) / 8192) // 32 * 32
b = torch.zeros(rows * 4096, dtype=torch.int16, device="cuda")
nl = rows * 64  # 128-B lines
g = torch.Generator(device="cpu").manual_seed(1)
perm = torch.randperm(nl, generator=g).to(torch.int32).cuda()
NB = 8; nlc = min(nl, 2048)
out = torch.zeros(NB, dtype=torch.int64, device="cuda"); sink = torch.zeros(1024, dtype=torch.int32, device="cuda")
fl = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
names = ["w2 (scattered 2-B)", "w2c (coalesced 2-B)", "w16 (16-B)"]
for rep in range(2):
    for kind in (0, 1, 2):
        ch, bk = [], []
        for it in range(10):
            fl.sum(); torch.cuda.synchronize()
            m.run_w(kind, b, rows); torch.cuda.synchronize()
            m.run_rchain(b, perm, nlc, out, sink, NB); torch.cuda.synchronize()
            ch.append(statistics.median(out.tolist()) / nlc)
            fl.sum(); torch.cuda.synchronize()
            m.run_w(kind, b, rows); torch.cuda.synchronize()
            a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); m.run_rbulk(b, sink); e.record(); torch.cuda.synchronize()
            bk.append(a.elapsed_time(e) * 1e3)
        print(f"{MB:.0f} MB {names[kind]:22s}: chain {statistics.median(ch):6.0f} cycles/load | bulk read {statistics.median(bk):7.2f} us", flush=True)
    # reference: read after a flush (DRAM) and after a plain read (L2-hot, clean)
    ch, bk = [], []
    for it in range(10):
        fl.sum(); torch.cuda.synchronize()
        m.run_rchain(b, perm, nlc, out, sink, NB); torch.cuda.synchronize(); ch.append(statistics.median(out.tolist()) / nlc)
        fl.sum(); torch.cuda.synchronize()
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); m.run_rbulk(b, sink); e.record(); torch.cuda.synchronize(); bk.append(a.elapsed_time(e) * 1e3)
    print(f"{MB:.0f} MB {'cold (after flush)':22s}: chain {statistics.median(ch):6.0f} cycles/load | bulk read {statistics.median(bk):7.2f} us", flush=True)
    ch, bk = [], []
    for it in range(10):
        m.run_rbulk(b, sink); torch.cuda.synchronize()
        m.run_rchain(b, perm, nlc, out, sink, NB); torch.cuda.synchronize(); ch.append(statistics.median(out.tolist()) / nlc)
        m.run_rbulk(b, sink); torch.cuda.synchronize()
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); m.run_rbulk(b, sink); e.record(); torch.cuda.synchronize(); bk.append(a.elapsed_time(e) * 1e3)
    print(f"{MB:.0f} MB {'L2-hot clean (re-read)':22s}: chain {statistics.median(ch):6.0f} cycles/load | bulk read {statistics.median(bk):7.2f} us", flush=True)
