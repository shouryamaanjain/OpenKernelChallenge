# Hopper generic (inline) memory compression test: allocate with cuMemCreate(COMP_GENERIC), fill with different data,
# time a cold-L2 streaming read (LDG.128, all loads in flight) vs a plain allocation. usage (container):
#   python scratch/hwcomp/hwcomp.py
import torch, sys, os
sys.path.insert(0, '/work/muse_bf16_proj')
from torch.utils.cpp_extension import load_inline
SRC = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/types.h>
__global__ void __launch_bounds__(512) rd_k(const int4* __restrict__ p, size_t nvec, int4* sink) {
  int4 a = make_int4(0, 0, 0, 0);
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += 4 * stride) {
    int4 v0 = __ldcs(p + i);
    int4 v1 = (i + stride < nvec) ? __ldcs(p + i + stride) : make_int4(0,0,0,0);
    int4 v2 = (i + 2 * stride < nvec) ? __ldcs(p + i + 2 * stride) : make_int4(0,0,0,0);
    int4 v3 = (i + 3 * stride < nvec) ? __ldcs(p + i + 3 * stride) : make_int4(0,0,0,0);
    a.x ^= v0.x ^ v1.x ^ v2.x ^ v3.x; a.y ^= v0.y ^ v1.y ^ v2.y ^ v3.y; a.z ^= v0.z ^ v1.z ^ v2.z ^ v3.z; a.w ^= v0.w ^ v1.w ^ v2.w ^ v3.w;
  }
  if (a.x == 0x7f3a2b1c && a.y == 3) sink[0] = a;
}
int64_t comp_supported() {
  int v = 0; CUdevice d; cuDeviceGet(&d, 0);
  cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, d);
  return v;
}
// returns device pointer of a mapped allocation (comp = 1: generic compression requested); out[0] = granted comp type
int64_t alloc(int64_t nbytes, int64_t comp, torch::Tensor info) {
  CUdevice d; cuDeviceGet(&d, 0);
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  if (comp) prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
  size_t gran = 0;
  cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  size_t sz = ((size_t)nbytes + gran - 1) / gran * gran;
  CUmemGenericAllocationHandle h;
  CUresult r = cuMemCreate(&h, sz, &prop, 0);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuMemCreate failed ", (int)r);
  CUmemAllocationProp got = {};
  cuMemGetAllocationPropertiesFromHandle(&got, h);
  info.data_ptr<int64_t>()[0] = got.allocFlags.compressionType;
  CUdeviceptr ptr;
  r = cuMemAddressReserve(&ptr, sz, 0, 0, 0); TORCH_CHECK(r == CUDA_SUCCESS, "reserve ", (int)r);
  r = cuMemMap(ptr, sz, 0, h, 0); TORCH_CHECK(r == CUDA_SUCCESS, "map ", (int)r);
  CUmemAccessDesc acc = {};
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE; acc.location.id = 0; acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  r = cuMemSetAccess(ptr, sz, &acc, 1); TORCH_CHECK(r == CUDA_SUCCESS, "access ", (int)r);
  return (int64_t)ptr;
}
void fill(int64_t ptr, torch::Tensor src) {
  cudaMemcpy((void*)ptr, src.data_ptr(), src.numel() * src.element_size(), cudaMemcpyDeviceToDevice);
  cudaDeviceSynchronize();
}
void rd(int64_t ptr, int64_t nbytes, torch::Tensor sink, int64_t grid) {
  rd_k<<<grid, 512>>>((const int4*)ptr, (size_t)nbytes / 16, (int4*)sink.data_ptr());
}
'''
CPP = "int64_t comp_supported();\nint64_t alloc(int64_t nbytes, int64_t comp, torch::Tensor info);\nvoid fill(int64_t ptr, torch::Tensor src);\nvoid rd(int64_t ptr, int64_t nbytes, torch::Tensor sink, int64_t grid);\n"
ext = load_inline("hwcomp_v1", cpp_sources=CPP, cuda_sources=SRC, functions=["comp_supported", "alloc", "fill", "rd"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
dev = "cuda"
print("generic compression supported:", ext.comp_supported(), flush=True)
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
w = W["pooler"].contiguous()                       # 4096 x 8192 bf16 = 64 MiB
u16 = w.view(torch.int16)
hi = ((u16 >> 8) & 0xFF).to(torch.uint8).contiguous()   # sign + 7 exponent bits plane (low entropy)
lo = (u16 & 0xFF).to(torch.uint8).contiguous()          # mantissa-ish plane (random)
NB = w.numel() * 2
datas = {
    "zeros": torch.zeros(NB, dtype=torch.uint8, device=dev),
    "bf16 weights": w.view(torch.uint8).flatten(),
    "hi plane x2": torch.cat([hi.flatten(), hi.flatten()]),
    "lo plane x2": torch.cat([lo.flatten(), lo.flatten()]),
    "random bytes": torch.randint(0, 256, (NB,), dtype=torch.uint8, device=dev),
}
sink = torch.zeros(4, dtype=torch.int32, device=dev)
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
nsm = torch.cuda.get_device_properties(0).multi_processor_count
def t_read(ptr, nb, grid, reps=21):
    ts = []
    for _ in range(reps):
        FL.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); ext.rd(ptr, nb, sink, grid); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    ts.sort(); return ts[len(ts) // 2]
info = torch.zeros(1, dtype=torch.int64)
for comp in (0, 1):
    for name, d in datas.items():
        ptr = ext.alloc(NB, comp, info)
        ext.fill(ptr, d)
        res = [t_read(ptr, NB, g) for g in (nsm * 2, nsm * 4)]
        print(f"comp={comp} (granted {int(info[0])}) {name:14s} 64 MiB cold read: " + " / ".join(f"{t:6.1f} us ({NB / t / 1e6:5.2f} TB/s)" for t in res), flush=True)
