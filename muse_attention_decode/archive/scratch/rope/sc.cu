#include <cstdio>
__global__ void k(const float* x, float* s, float* c) { float a, b; sincosf(x[threadIdx.x], &a, &b); s[threadIdx.x] = a; c[threadIdx.x] = b; }
