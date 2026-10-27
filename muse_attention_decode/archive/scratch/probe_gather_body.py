# ======================================================== H200 gather-order probe at import
def _gprobe():
    import time, statistics
    from torch.utils.cpp_extension import load_inline
    src = r"""
#include <torch/extension.h>
#include <cstdint>
#define DEVI __device__ __forceinline__
DEVI void cpa(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(s) : "memory"); }
DEVI void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEVI void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
// decode-like: 128 threads, 2 CTAs/SM, tiles of 64 keys x (K 128 B + V 128 B), PD tiles in flight
template <int PD>
__global__ void __launch_bounds__(128, 2) gk(const int* __restrict__ idx, const uint8_t* __restrict__ K, const uint8_t* __restrict__ V, int NT, int* out) {
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, fc = lane & 7, ftk = 4 * warp + (lane >> 3);
  const int* myidx = idx + (size_t)blockIdx.x * NT * 64;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  auto issue = [&](int tl) {
    if (tl < NT) {
      const uint32_t st = base + (tl % (PD + 1)) * 16384;
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const int tk = ftk + 16 * kk;
        const uint32_t r = __ldg(myidx + tl * 64 + tk);
        cpa(st + tk * 256 + fc * 16, K + (size_t)r * 128 + fc * 16);
        cpa(st + tk * 256 + 128 + fc * 16, V + (size_t)r * 128 + fc * 16);
      }
    }
    commit();
  };
  for (int tl = 0; tl < PD; tl++) issue(tl);
  unsigned acc = 0;
  for (int it = 0; it < NT; it++) {
    waitg<PD - 1>();
    __syncthreads();
    acc += sm[(it % (PD + 1)) * 16384 + tid * 128];
    __syncthreads();
    issue(it + PD);
  }
  if (acc == 0x12345678) out[0] = acc;
}
void run(torch::Tensor idx, torch::Tensor K, torch::Tensor V, int64_t ncta, int64_t NT, int64_t pd, torch::Tensor out) {
  auto fn = pd == 2 ? gk<2> : gk<3>;
  const int smem = (int)(pd + 1) * 16384;
  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  fn<<<(int)ncta, 128, smem>>>(idx.data_ptr<int>(), K.data_ptr<uint8_t>(), V.data_ptr<uint8_t>(), (int)NT, out.data_ptr<int>());
}
"""
    m = load_inline("gprobe1", cpp_sources="void run(torch::Tensor idx, torch::Tensor K, torch::Tensor V, int64_t ncta, int64_t NT, int64_t pd, torch::Tensor out);",
                    cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    dev = torch.device("cuda")
    rows = 32 * 86000
    K = torch.ones(rows * 128, dtype=torch.uint8, device=dev); V = torch.ones(rows * 128, dtype=torch.uint8, device=dev)
    flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)
    out = torch.zeros(4, dtype=torch.int32, device=dev)
    g = torch.Generator(device=dev).manual_seed(3)
    ncta = 264
    NT = (32 * 80000) // (ncta * 64)
    n = ncta * NT * 64
    perm = torch.randperm(rows, generator=g, device=dev)[:n].to(torch.int32)
    def variant(mode):
        x = perm.view(ncta, NT * 64)
        if mode == "sorted":
            x = torch.sort(x, dim=1).values
        elif mode.startswith("bucket"):
            nb = int(mode[6:])
            key = (x.long() * nb // rows) * (1 << 32) + torch.arange(x.shape[1], device=dev)[None, :]
            x = torch.gather(x, 1, torch.sort(key, dim=1).indices)
        elif mode == "globalsorted":
            x = torch.sort(perm).values.view(NT * 64, ncta).t()
        return x.contiguous().view(-1)
    def tm(idx, pd, reps=15):
        ts = []
        for r in range(reps):
            flush.sum(); torch.cuda.synchronize()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); m.run(idx, K, V, ncta, NT, pd, out); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        return statistics.median(ts[2:])
    bytes_ = n * 256
    print("GPROBE", torch.cuda.get_device_name(), f"ncta {ncta} NT {NT} MB {bytes_ / 1e6:.0f}", flush=True)
    for mode in ["random", "bucket8", "bucket32", "bucket128", "bucket512", "sorted", "globalsorted"]:
        idx = variant(mode)
        for pd in (2, 3):
            t = tm(idx, pd)
            print(f"GPROBE {mode:13s} PD {pd}: {t:8.2f} us  {bytes_ / t / 1e6:6.2f} TB/s", flush=True)

try:
    _gprobe()
except Exception as _e:
    print("GPROBE failed", repr(_e)[:400], flush=True)
