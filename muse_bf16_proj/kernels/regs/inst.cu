#include "../../src/rd.cu"
// qkv m=1 pick: MT1 ST1 WK16 S1 RT1 D9 XJ0 OB2 CP2 KUC8, OPT 8193 (VE + no order points)
template __global__ void rd::kern<1, 1, 16, 1, 1, 1, 0, 2, 2, 8, 8193, 1>(const uint8_t*, const __nv_bfloat16*, __nv_bfloat16*, const uint32_t*, int, int, int, int, uint32_t, int);
// same without VE (no escapes)
template __global__ void rd::kern<1, 1, 16, 1, 1, 1, 0, 2, 2, 8, 1 | 1024, 1>(const uint8_t*, const __nv_bfloat16*, __nv_bfloat16*, const uint32_t*, int, int, int, int, uint32_t, int);
// VE + no x
template __global__ void rd::kern<1, 1, 16, 1, 1, 1, 0, 2, 2, 8, 8193 | 512, 1>(const uint8_t*, const __nv_bfloat16*, __nv_bfloat16*, const uint32_t*, int, int, int, int, uint32_t, int);
// pooler m=1 pick: MT1 ST1 WK16 S1 RT1 D9 XJ0 OB2 CP0 KUC8 OPT 8203 (NE + VE)
template __global__ void rd::kern<1, 1, 16, 1, 1, 1, 0, 2, 0, 8, 8203, 1>(const uint8_t*, const __nv_bfloat16*, __nv_bfloat16*, const uint32_t*, int, int, int, int, uint32_t, int);
template __global__ void rd::kern<1, 1, 16, 1, 1, 1, 0, 2, 0, 8, 11 | 1024, 1>(const uint8_t*, const __nv_bfloat16*, __nv_bfloat16*, const uint32_t*, int, int, int, int, uint32_t, int);
