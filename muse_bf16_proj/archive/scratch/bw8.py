# DRAM streaming variants (cold L2, CUDA graph timing): L2 prefetch hints, LDG vs cp.async vs bulk, and
# hardware compressible memory (cuMemCreate + CU_MEM_ALLOCATION_COMP_GENERIC).
import os, sys, statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
template <int H> DEV void cp16(uint32_t dst, const void* src) {
  if (H == 0) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
  if (H == 1) asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
  if (H == 2) asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
// mode: 0 = interleaved units (unit i of CTA c at i*G + c, per warp: warp + 16 n), 1 = contiguous per CTA
template <int H, int R>
__global__ void __launch_bounds__(512, 1) stream(const uint8_t* __restrict__ w, int nunits, int mode, float* sink) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, G = gridDim.x, c = blockIdx.x;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * R * 1536;
  const int per = nunits / G + (c < nunits % G ? 1 : 0);
  const int beg = c * (nunits / G) + min(c, nunits % G);
  const int mine = (per - warp + 15) / 16;
  auto addr = [&](int n) -> const uint8_t* {
    const int i = warp + 16 * n;
    const long idx = mode == 0 ? (long)i * G + c : (long)beg + i;
    return w + idx * 1536 + lane * 16;
  };
  auto issue = [&](int n) {
    const uint8_t* p = addr(n);
    const uint32_t sb = ring + (n % R) * 1536;
    cp16<H>(sb + lane * 16, p); cp16<H>(sb + 512 + lane * 16, p + 512); cp16<H>(sb + 1024 + lane * 16, p + 1024);
  };
  for (int n = 0; n < R; n++) { if (n < mine) issue(n); cp_commit(); }
  float acc = 0.f;
  for (int n = 0; n < mine; n++) {
    cp_wait<R - 1>(); __syncwarp();
    uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(ring + (n % R) * 1536 + lane * 4));
    acc += __int_as_float(v & 0x3f800001u);
    __syncwarp();
    if (n + R < mine) issue(n + R);
    cp_commit();
  }
  cp_wait<0>();
  if (acc == 12345.f) sink[0] = acc;
}
// LDG variant: U units in flight per warp in registers, L2::256B optional
template <int H, int U>
__global__ void __launch_bounds__(512, 1) ldgk(const uint8_t* __restrict__ w, int nunits, int mode, float* sink) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, G = gridDim.x, c = blockIdx.x;
  const int per = nunits / G + (c < nunits % G ? 1 : 0);
  const int beg = c * (nunits / G) + min(c, nunits % G);
  uint32_t acc = 0;
  for (int i0 = warp; i0 < per; i0 += 16 * U) {
    uint4 v[U][3];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = i0 + 16 * u;
      if (i < per) {
        const long idx = mode == 0 ? (long)i * G + c : (long)beg + i;
        const uint8_t* p = w + idx * 1536 + lane * 16;
#pragma unroll
        for (int j = 0; j < 3; j++) {
          if (H == 2) asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u][j].x), "=r"(v[u][j].y), "=r"(v[u][j].z), "=r"(v[u][j].w) : "l"(p + 512 * j));
          else asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u][j].x), "=r"(v[u][j].y), "=r"(v[u][j].z), "=r"(v[u][j].w) : "l"(p + 512 * j));
        }
      } else { v[u][0] = v[u][1] = v[u][2] = make_uint4(0, 0, 0, 0); }
    }
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int j = 0; j < 3; j++) acc ^= v[u][j].x ^ v[u][j].y ^ v[u][j].z ^ v[u][j].w;
  }
  if (acc == 0x12345678u) sink[0] = 1.f;
}
void run(torch::Tensor w, int64_t nunits, int64_t G, int64_t kind, int64_t H, int64_t R, int64_t mode, torch::Tensor sink) {
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* p = (const uint8_t*)w.data_ptr(); float* s = (float*)sink.data_ptr();
#define SL(h, r) if (kind == 0 && H == h && R == r) { auto kf = stream<h, r>; static bool i = false; if (!i) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, 16 * r * 1536); i = true; } kf<<<G, 512, 16 * r * 1536, st>>>(p, nunits, mode, s); return; }
  SL(0, 3) SL(0, 4) SL(0, 6) SL(1, 3) SL(1, 4) SL(1, 6) SL(2, 3) SL(2, 4) SL(2, 6)
#define LL(h, u) if (kind == 1 && H == h && R == u) { ldgk<h, u><<<G, 512, 0, st>>>(p, nunits, mode, s); return; }
  LL(0, 2) LL(0, 3) LL(0, 4) LL(2, 2) LL(2, 3) LL(2, 4)
  TORCH_CHECK(false, "no variant");
}
// compressible allocation via the driver API; returns the device pointer (leaked on purpose for the test)
int64_t comp_alloc(int64_t bytes, int64_t comp) {
  CUdevice dev; cuCtxGetDevice(&dev);
  int sup = 0; cuDeviceGetAttribute(&sup, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev);
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED; prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE; prop.location.id = dev;
  prop.allocFlags.compressionType = comp ? CU_MEM_ALLOCATION_COMP_GENERIC : 0;
  size_t gran = 0; cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
  size_t sz = ((size_t)bytes + gran - 1) / gran * gran;
  CUmemGenericAllocationHandle h; CUresult r = cuMemCreate(&h, sz, &prop, 0);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuMemCreate failed ", (int)r);
  CUmemAllocationProp got = {}; cuMemGetAllocationPropertiesFromHandle(&got, h);
  printf("compression supported %d, requested %d, granted %d, size %zu\n", sup, (int)comp, (int)got.allocFlags.compressionType, sz);
  CUdeviceptr ptr; TORCH_CHECK(cuMemAddressReserve(&ptr, sz, 0, 0, 0) == CUDA_SUCCESS, "reserve");
  TORCH_CHECK(cuMemMap(ptr, sz, 0, h, 0) == CUDA_SUCCESS, "map");
  CUmemAccessDesc ad = {}; ad.location = prop.location; ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  TORCH_CHECK(cuMemSetAccess(ptr, sz, &ad, 1) == CUDA_SUCCESS, "access");
  return (int64_t)ptr;
}
torch::Tensor wrap(int64_t ptr, int64_t bytes) {
  return torch::from_blob((void*)ptr, {bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
}
"""
CPP = """void run(torch::Tensor w, int64_t nunits, int64_t G, int64_t kind, int64_t H, int64_t R, int64_t mode, torch::Tensor sink);
int64_t comp_alloc(int64_t bytes, int64_t comp);
torch::Tensor wrap(int64_t ptr, int64_t bytes);"""
ext = load_inline("bw7", cpp_sources=CPP, cuda_sources=SRC, functions=["run", "comp_alloc", "wrap"],
                  extra_cuda_cflags=["-O3", "-arch=sm_90a"], extra_ldflags=["-lcuda"])
dev = torch.device("cuda")
NU = 32768
flb = torch.ones(80 << 20, dtype=torch.float32, device=dev)   # 320 MB flush
sink = torch.zeros(4, device=dev)
def graph(fn):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x0 = torch.zeros(1, device=dev)
gfix = graph(lambda: x0.add_(1))
def tg(gs, reps=31):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            flb.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
nb = NU * 1536
wts = (torch.randn(nb // 2, device=dev) * (8192 ** -0.5)).to(torch.bfloat16).view(torch.uint8)
rnd = torch.randint(0, 256, (nb,), dtype=torch.uint8, device=dev)

def pat(name):
    t = torch.empty(nb, dtype=torch.uint8, device=dev)
    r = torch.randint(0, 256, (nb,), dtype=torch.uint8, device=dev)
    if name == "const3F": t.fill_(0x3F)
    elif name.startswith("alt"):   # alternate zero / random blocks of B bytes
        B = int(name[3:]); v = r.view(-1, 2, B).clone(); v[:, 0] = 0; t.copy_(v.view(-1))
    elif name == "half16": v = r.view(-1, 32).clone(); v[:, :16] = 0; t.copy_(v.view(-1))
    elif name == "nib": t.copy_(r & 15)
    elif name == "bf16hi": v = r.view(-1, 2).clone(); v[:, 1] = 0x3F; t.copy_(v.view(-1))
    elif name == "w32hi": v = r.view(-1, 4).clone(); v[:, 2] = 0x80; v[:, 3] = 0x3F; t.copy_(v.view(-1))
    elif name == "sparse1": v = r.clone(); v[torch.rand(nb, device=dev) > 0.01] = 0; t.copy_(v)
    elif name == "rnd": t.copy_(r)
    return t
cfgs = []
G = 132
for name in ["rnd", "const3F", "alt32", "alt64", "alt128", "alt256", "alt512", "alt2048", "half16", "nib", "bf16hi", "w32hi", "sparse1"]:
    t = ext.wrap(ext.comp_alloc(nb, 1), nb); t.copy_(pat(name))
    cfgs.append((f"comp {name}", lambda b=t: ext.run(b, NU, G, 0, 0, 4, 0, sink)))
    if name in ("alt128", "rnd"):
        p = pat(name); cfgs.append((f"plain {name}", lambda b=p: ext.run(b, NU, G, 0, 0, 4, 0, sink)))
torch.cuda.synchronize()
gs = [graph(f) for _, f in cfgs]
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    ts = tg(gs + [gfix])
for (n, _), t in zip(cfgs, ts):
    d = t - ts[-1]
    print(f"{n:42s} {d:7.2f} us  {nb / d / 1e6:5.2f} TB/s")
