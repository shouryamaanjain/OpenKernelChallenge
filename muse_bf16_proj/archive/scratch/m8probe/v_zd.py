def patch(src):
    old = """__syncwarp();
stage_z(zst, acc, g, c, nt);
__syncwarp();
if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);
if (hb == NBAT - 1 && !dry && threadIdx.x == 0 && n < 12) TF(3 * n + 2);
const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
#pragma unroll
for (int i = 0; i < MAXT / 2; i++) {
const int idx = lane + 32 * i;
if (idx < 16 * nt) {
const float4 v = *reinterpret_cast<const float4*>(zst + (idx >> 4) * ZST_LD + 4 * (idx & 15));
if (!dry) red_add_v4(zt[i] + rb, v);
}
}
if (!dry && threadIdx.x == 0 && n >= 8 && n < 12) TF(40 + n - 8);"""
    new = """if (nt == 1) {
__syncwarp();
if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);
if (hb == NBAT - 1 && !dry && threadIdx.x == 0 && n < 12) TF(3 * n + 2);
const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
if (c == 0 && !dry) {
float* zb = zt[0] - 4 * (lane & 15) + rb + g;
#pragma unroll
for (int ii = 0; ii < 4; ii++) { red_add_f1(zb + 16 * ii, acc[ii][0]); red_add_f1(zb + 16 * ii + 8, acc[ii][2]); }
}
if (!dry && threadIdx.x == 0 && n >= 8 && n < 12) TF(40 + n - 8);
} else {
""" + old + """
}"""
    assert src.count(old) == 1, src.count(old)
    src = src.replace(old, new)
    a = """__device__ __forceinline__ void red_add_if(float* a, float v, bool pr) {"""
    assert src.count(a) == 1
    src = src.replace(a, """__device__ __forceinline__ void red_add_f1(float* a, float v) {
asm volatile("red.global.add.f32 [%0], %1;" :: "l"(a), "f"(v) : "memory");
}
""" + a)
    return src
