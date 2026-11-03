"""v457 MP256: moeprep may run with 256-thread CTAs (2 x 8 columns per thread, 8 routing warps per CTA). Why: at T 9..32 the
pooler (wgemmc, 119-122 regs x 320 threads) leaves only ~4.1-4.9K registers in the SM sub-partitions holding 3 of its 10
warps, and a 512-thread moeprep CTA needs 4 warps x 1280 regs per sub-partition -> it cannot sit beside the pooler and only
starts as the pooler's CTAs exit (TL: d16 / d32 moeprep +3.7 / +4.7 us after the pooler on the H200, T = 8: +1.8). With 256
threads it needs 2 warps per sub-partition. Host: clear bit 32 -> 256 threads; knob _MP256 (minimum T).
usage: python dev/build_v457.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)


rep("""__global__ void __launch_bounds__(512, 3) moeprep_kernel(""", """__global__ void __launch_bounds__(512, 2) moeprep_kernel(""")
rep("""if ((int)blockIdx.x < T) {
const int t = blockIdx.x, i0 = tid * 8;
const float4 g0 = __ldg((const float4*)(gain + i0)), g1 = __ldg((const float4*)(gain + i0 + 4));
if (clear & 2) PDL_TRIGGER();
PDL_WAIT(); if (!(clear & 2)) PDL_TRIGGER();
float v[8];
float* pr = p + (size_t)t * ldp + i0;
*(float4*)&v[0] = __ldcg((const float4*)pr); *(float4*)&v[4] = __ldcg((const float4*)(pr + 4));
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) ss += v[k] * v[k];
const float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
if (clear & 1) { reinterpret_cast<float4*>(pr)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(pr)[1] = make_float4(0.f, 0.f, 0.f, 0.f); }
else if ((tid & 3) == 0) l2_discard(pr);
if (hdead && tid < 128) l2_discard(hdead + (size_t)t * 8192 + tid * 64);
__align__(16) __nv_bfloat162 hv[4];
hv[0] = __floats2bfloat162_rn(v[0] * r * g0.x, v[1] * r * g0.y);
hv[1] = __floats2bfloat162_rn(v[2] * r * g0.z, v[3] * r * g0.w);
hv[2] = __floats2bfloat162_rn(v[4] * r * g1.x, v[5] * r * g1.y);
hv[3] = __floats2bfloat162_rn(v[6] * r * g1.z, v[7] * r * g1.w);
*(uint4*)(pn + (size_t)t * 4096 + i0) = *(uint4*)hv;
return;
}
const int lane = tid & 31, gw = ((int)blockIdx.x - T) * 16 + (tid >> 5);""",
"""if ((int)blockIdx.x < T) {
const int t = blockIdx.x, nh = 512 / (int)blockDim.x;   // v457: 1 (512 threads) or 2 (256) halves of 8 columns
float4 g[2][2];
#pragma unroll
for (int h = 0; h < 2; h++)
if (h < nh) { const int i0 = tid * 8 + h * 2048; g[h][0] = __ldg((const float4*)(gain + i0)); g[h][1] = __ldg((const float4*)(gain + i0 + 4)); }
if (clear & 2) PDL_TRIGGER();
PDL_WAIT(); if (!(clear & 2)) PDL_TRIGGER();
float v[2][8];
float ss = 0.f;
#pragma unroll
for (int h = 0; h < 2; h++)
if (h < nh) {
const float* pr = p + (size_t)t * ldp + tid * 8 + h * 2048;
*(float4*)&v[h][0] = __ldcg((const float4*)pr); *(float4*)&v[h][4] = __ldcg((const float4*)(pr + 4));
#pragma unroll
for (int k = 0; k < 8; k++) ss += v[h][k] * v[h][k];
}
const float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
if (hdead && tid < 128) l2_discard(hdead + (size_t)t * 8192 + tid * 64);
#pragma unroll
for (int h = 0; h < 2; h++)
if (h < nh) {
const int i0 = tid * 8 + h * 2048;
float* pr = p + (size_t)t * ldp + i0;
if (clear & 1) { reinterpret_cast<float4*>(pr)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(pr)[1] = make_float4(0.f, 0.f, 0.f, 0.f); }
else if ((tid & 3) == 0) l2_discard(pr);
const float4 g0 = g[h][0], g1 = g[h][1];
__align__(16) __nv_bfloat162 hv[4];
hv[0] = __floats2bfloat162_rn(v[h][0] * r * g0.x, v[h][1] * r * g0.y);
hv[1] = __floats2bfloat162_rn(v[h][2] * r * g0.z, v[h][3] * r * g0.w);
hv[2] = __floats2bfloat162_rn(v[h][4] * r * g1.x, v[h][5] * r * g1.y);
hv[3] = __floats2bfloat162_rn(v[h][6] * r * g1.z, v[h][7] * r * g1.w);
*(uint4*)(pn + (size_t)t * 4096 + i0) = *(uint4*)hv;
}
return;
}
const int lane = tid & 31, gw = ((int)blockIdx.x - T) * ((int)blockDim.x >> 5) + (tid >> 5);""")
rep("""int* rf = (clear & 8) ? rfl.data_ptr<int>() : nullptr;
launch_pdl(moeprep_kernel, dim3(T + (route ? (T + 15) / 16 : 0)), dim3(512), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(),""",
    """int* rf = (clear & 8) ? rfl.data_ptr<int>() : nullptr;
const int mpn = (clear & 32) ? 256 : 512, mpw = mpn / 32;   // v457 MP256
launch_pdl(moeprep_kernel, dim3(T + (route ? (T + mpw - 1) / mpw : 0)), dim3(mpn), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(),""")
rep("""(__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), (int)T,
hdead.numel() ? (const __nv_bfloat16*)hdead.data_ptr() : (const __nv_bfloat16*)nullptr, (int)clear,""",
    """(__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), (int)T,
hdead.numel() ? (const __nv_bfloat16*)hdead.data_ptr() : (const __nv_bfloat16*)nullptr, (int)(clear & 31),""")
rep("""                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0), rfl, 132)""",
    """                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0) | (32 if (_MP256 and T >= _MP256) else 0), rfl, 132)""")
rep("""ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0, h, 1, st["nozi"], 0)""",
    """ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0, h, 1 | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0)""")
rep("""ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0 if _MPDRY32 else 4, st["nozi"], 0)""",
    """ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, (0 if _MPDRY32 else 4) | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0)""")
rep('_ERT = int(os.environ.get("MUSE_ERT", "0"))', '_ERT = int(os.environ.get("MUSE_ERT", "0"))\n_MP256 = int(os.environ.get("MUSE_MP256", "0"))   # v457: 256-thread moeprep CTAs for T >= this (0 = off)')
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
