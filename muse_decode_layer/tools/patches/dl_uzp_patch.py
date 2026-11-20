#!/usr/bin/env python3
"""Layer patch UZP: the T = 1 z-mode unpooler (wgemm ZM) builds its B tiles in parallel on the consumer warps.

Today warp 8 alone turns z (moe8's FP32 per-route rows) into the bf16 B tile of every unit after the PDL wait, unit by
unit (local d1 stamps: z loaded +1.3 us after the last moe8 exit, B tiles done med +2.3 / max +3.3), so more units per
CTA (UZK 6 / 8, which would leave the late-entering CTAs without work) cost more than they save. With UZP the 8 consumer
warps each build one unit's B tile right after their PDL wait (same arithmetic, same smem layout and swizzle, same
zss atomics), then run the unchanged wgmma loop; warp 8 only issues the weight copies. Exactness: identical B bytes.
Knob MUSE_UZP (bit 28 of the wgemmz prew word; default 0 = today's code path). Combine with MUSE_UZK 8 (64 CTAs x 8 units).
usage: dl_uzp_patch.py BASE OUT [--default 0|1] [--rename SFX]
"""
import sys

base, out = sys.argv[1], sys.argv[2]
arg = lambda k, d="": sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
dflt, rename = arg("--default", "0"), arg("--rename")
s = open(base).read()


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


a0 = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
a1 = s.index('"""', a0)
cu = s[a0:a1]
w0 = cu.index("template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(")
w1 = cu.index("static void make_map_rows(", w0)
wk = cu[w0:w1]
wk = rep1(wk, "template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(",
          "template <int TN, int S, bool ZM = false, int ZMU = 4, bool ZP = false>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(")
# warp 8: with ZP only the weight copies (+ wait / trigger), no B build
wk = rep1(wk, """if constexpr (zm) {
constexpr int MU = ZMU;
const int c = lane >> 2, q = lane & 3;""", """if constexpr (zm && ZP) {
PDL_WAIT();
if (lane == 0) PDL_TRIGGER();
return;
}
if constexpr (zm) {
constexpr int MU = ZMU;
const int c = lane >> 2, q = lane & 3;""")
# consumers: build the B tile of unit `warp` right after the wait (static inputs loaded before it)
wk = rep1(wk, """PDL_WAIT();
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];""", """float4 zpw4_[4];
float zgs_ = 0.f;
int zls_ = 0;
if constexpr (ZM && ZP) {
if (warp < nu) {
const int q = lane & 3, kc = (u0 + warp) % KC;
const float4* wp4 = reinterpret_cast<const float4*>(zpw + kc * 64 + q * 16);
#pragma unroll
for (int jj = 0; jj < 4; jj++) zpw4_[jj] = __ldg(wp4 + jj);
zgs_ = __ldg(zgs2 + lane);
zls_ = *zls;
}
}
PDL_WAIT();
if constexpr (ZM && ZP) {
if (warp < nu) {
const int i = warp, c = lane >> 2, q = lane & 3;
const int u = u0 + i, kc = u % KC, rb = u / KC;
const int idc = c < T ? __ldcg(zids + c) : -1;
const float4* zp4 = reinterpret_cast<const float4*>(zr + (size_t)c * 4096 + kc * 64 + q * 16);
float4 zv4[4];
#pragma unroll
for (int jj = 0; jj < 4; jj++) zv4[jj] = __ldcg(zp4 + jj);
const int e = idc - zls_;
const bool loc = c < T && e >= 0 && e < 32;
const float gg = __shfl_sync(0xffffffffu, zgs_, loc ? e : 0);
const float g = loc ? gg : 0.f;
float v[16];
#pragma unroll
for (int jj = 0; jj < 4; jj++) {
const float4 w = zpw4_[jj];
v[4 * jj] = zv4[jj].x * g * w.x; v[4 * jj + 1] = zv4[jj].y * g * w.y;
v[4 * jj + 2] = zv4[jj].z * g * w.z; v[4 * jj + 3] = zv4[jj].w * g * w.w;
}
if (rb == 0) {
float ss = 0.f;
#pragma unroll
for (int jj = 0; jj < 16; jj++) ss += v[jj] * v[jj];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
if (q == 0 && loc) atomicAdd(zss + c, ss);
}
uint32_t h[8];
#pragma unroll
for (int jj = 0; jj < 8; jj++) {
__nv_bfloat162 b2 = __floats2bfloat162_rn(v[2 * jj], v[2 * jj + 1]);
h[jj] = *reinterpret_cast<uint32_t*>(&b2);
}
unsigned char* bt = smem + i * STG + ABYTES;
*reinterpret_cast<uint4*>(bt + c * 128 + (((2 * q) ^ (c & 7)) << 4)) = make_uint4(h[0], h[1], h[2], h[3]);
*reinterpret_cast<uint4*>(bt + c * 128 + (((2 * q + 1) ^ (c & 7)) << 4)) = make_uint4(h[4], h[5], h[6], h[7]);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&full[i]));
}
}
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];""")
cu = cu[:w0] + wk + cu[w1:]
# launcher + host dispatch
cu = rep1(cu, """template <int TN, int S, bool ZM = false, int ZMU = 4>
static void wgemm_launch(""", """template <int TN, int S, bool ZM = false, int ZMU = 4, bool ZP = false>
static void wgemm_launch(""")
cu = rep1(cu, "auto k = wgemm_kernel<TN, S, ZM, ZMU>;", "auto k = wgemm_kernel<TN, S, ZM, ZMU, ZP>;")
cu = rep1(cu, """const int zk = (int)((prew >> 24) & 0xff);
TORCH_CHECK(zk == 0 ?""", """const int zk = (int)((prew >> 24) & 0x0f);
const bool zpar = (prew >> 28) & 1;
TORCH_CHECK(zk == 0 ?""")
cu = rep1(cu, """if (zk > 4) wgemm_launch<8, 8, true, 8>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zb.numel() >= 4 ? (float4*)zb.data_ptr<float>() : nullptr,
zb.numel() >= 4 ? (int)(zb.numel() / 4) : 0, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);
else wgemm_launch<8, 6, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zb.numel() >= 4 ? (float4*)zb.data_ptr<float>() : nullptr,
zb.numel() >= 4 ? (int)(zb.numel() / 4) : 0, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);""",
"""float4* zbp = zb.numel() >= 4 ? (float4*)zb.data_ptr<float>() : nullptr;
const int zbn = zb.numel() >= 4 ? (int)(zb.numel() / 4) : 0;
if (zk > 4 && zpar) wgemm_launch<8, 8, true, 8, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zbp, zbn, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);
else if (zk > 4) wgemm_launch<8, 8, true, 8>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zbp, zbn, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);
else if (zpar) wgemm_launch<8, 6, true, 4, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zbp, zbn, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);
else wgemm_launch<8, 6, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zbp, zbn, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);""")
s = s[:a0] + cu + s[a1:]
# layer knob
s = rep1(s, '_UZK = int(os.environ.get("MUSE_UZK", "4"))', '_UZK = int(os.environ.get("MUSE_UZK", "4"))\n_UZP = int(os.environ.get("MUSE_UZP", "%s"))' % dflt)
s = rep1(s, 'ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW | (_UZK << 24),',
         'ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW | (_UZK << 24) | ((_UZP & 1) << 28),')
if rename:
    s = rep1(s, 'load_inline("muse_layer_v384g60", ', 'load_inline("muse_layer_v384g60%s", ' % rename)
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (%+d)" % (len(s.encode()) - len(open(base).read().encode())))
