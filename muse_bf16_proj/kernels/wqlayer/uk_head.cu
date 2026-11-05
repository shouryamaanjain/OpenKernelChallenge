UK_SRC = r"""
#define LAYER_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define LAYER_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define RD_NO_LEGACY 1
#define RD_ER4 1
#define RD_ESR 16
#define D9_LAYOUT 1
#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16) RDX(1, 1, 16, 1, 8, 8388837) RDX(2, 1, 4, 4, 8, 8438883) RDX(1, 1, 16, 1, 8, 9007199263129829) RDX(1, 1, 16, 1, 8, 9007199263130213) RDX(1, 1, 16, 1, 8, 9007199263130341)
#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4) X(128, 1, 1, 12, 8, 1, 4) X(32, 1, 3, 16, 16, 1, 4)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#endif
#ifndef RD_ESR
#define RD_ESR 32
#endif
#ifndef LAYER_WAIT
#define LAYER_WAIT()
#endif
#ifndef LAYER_TRIGGER
#define LAYER_TRIGGER()
#endif
namespace rd {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {