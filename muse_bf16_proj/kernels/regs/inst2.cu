#include "../../src/rd.cu"
template __global__ void rd::kern<1, 1, 16, 1, 1, 1, 0, 2, 2, 8, 8193 | 131072, 1>(const uint8_t*, const __nv_bfloat16*, __nv_bfloat16*, const uint32_t*, int, int, int, int, uint32_t, int);
template __global__ void rd::kern<1, 1, 16, 1, 1, 1, 0, 2, 0, 8, 8203 | 131072, 1>(const uint8_t*, const __nv_bfloat16*, __nv_bfloat16*, const uint32_t*, int, int, int, int, uint32_t, int);
