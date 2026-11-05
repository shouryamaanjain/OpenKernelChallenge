__global__ void h2p_pred_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int n16, long long spin,
const uint4* __restrict__ big, long long nbig16, uint4* __restrict__ sink) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
long long t0 = clock64();
if (threadIdx.x == 0) { while (clock64() - t0 < spin) {} }
__syncthreads();
uint4 acc = make_uint4(0, 0, 0, 0);
for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nbig16; i += (long long)gridDim.x * blockDim.x * 4) {
uint4 v[4];
#pragma unroll
for (int u = 0; u < 4; u++) { const long long k = i + (long long)u * gridDim.x * blockDim.x; v[u] = k < nbig16 ? __ldcs(big + k) : make_uint4(0, 0, 0, 0); }
#pragma unroll
for (int u = 0; u < 4; u++) { acc.x ^= v[u].x; acc.y ^= v[u].y; acc.z ^= v[u].z; acc.w ^= v[u].w; }
}
if (acc.x == 0x12345678u && acc.y == 0x9abcdef0u) sink[0] = acc;
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
void h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us, int64_t carve, torch::Tensor big, int64_t big_off, int64_t big_bytes, torch::Tensor sink) {
int n16 = (int)(dst.numel() * dst.element_size() / 16);
static int last = -2;
if (carve != last) { cudaFuncSetAttribute(h2p_pred_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, (int)carve); last = (int)carve; }
h2p_pred_kernel<<<132, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), (uint4*)dst.data_ptr(), n16, (long long)(spin_us * 1980.0),
(const uint4*)((const char*)big.data_ptr() + big_off), big_bytes / 16, (uint4*)sink.data_ptr());
}
