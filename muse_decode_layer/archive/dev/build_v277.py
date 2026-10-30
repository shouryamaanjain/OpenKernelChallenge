# v277 = v276 + pooler-tail prep (knob _PTP, default 1): at T <= 32 the pooler + router GEMV (wgemmc) finishes moeprep's work
# itself instead of a separate kernel: every CTA counts itself done (fence + atomic) once its flushes / escapes are out;
# T = 1: the last CTA normalizes p -> pn and routes token 0; T > 1: all CTAs wait for the count (an end-of-kernel barrier
# while nothing streams, ~1 us), then CTA t < T normalizes token t and CTAs [T, T + ceil(T / 8)) route 8 tokens each
# (one warp per token, moeprep's exact math). The persistent p / logits accumulators are zeroed after reading as before.
# Removes the moeprep kernel + one PDL boundary at every T <= 32 shape (st274 stamps: moeprep 3.4 us at d1, 4.0 at v1,
# 3.0-3.4 at d16 / d32 after the pooler's exit).
# usage: python build_v277.py sub_v276.py sub_v277.py
import re
import sys

SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:200])
    s = s.replace(old, new)


# ---- 1. device code: the tail (normalization + routing), inserted before the wgemmc kernel
TAIL = r'''
// ---- v277 pooler-tail prep: moeprep's work at the end of the pooler + router GEMV (T <= 32) ----
struct PtpArgs { int* cnt; const float* bias; const float* gain; __nv_bfloat16* pn; int* ids; float* wts; int on; };
static const PtpArgs PTP_NONE = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0};
DEV void ptp_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
#ifndef MP_CAS
#define MP_CAS(a, b) { const uint32_t hi_ = max(a, b), lo_ = min(a, b); a = hi_; b = lo_; }
#endif
// p row t (fp32, ldp = N0) -> pn[t] = bf16(rms(p) * gain), 256 threads x 16 features; the row is zeroed after reading
DEV void ptp_norm(const float* __restrict__ p, int ldp, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn,
                  int t, int tid, float* red) {
    const int i0 = tid * 16;
    float* pr = const_cast<float*>(p) + (size_t)t * ldp + i0;
    float v[16];
    #pragma unroll
    for (int q = 0; q < 4; q++) *(float4*)&v[4 * q] = __ldcg((const float4*)(pr + 4 * q));
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; k++) ss += v[k] * v[k];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) red[warp] = ss;
    ptp_bar(3, 256);
    float tot = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; w++) tot += red[w];
    const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
    #pragma unroll
    for (int q = 0; q < 4; q++) *(float4*)(pr + 4 * q) = make_float4(0.f, 0.f, 0.f, 0.f);   // zero for the next call
    __align__(16) __nv_bfloat162 hv[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const float2 g = __ldg((const float2*)(gain + i0 + 2 * k));
        hv[k] = __floats2bfloat162_rn(v[2 * k] * r * g.x, v[2 * k + 1] * r * g.y);
    }
    *(uint4*)(pn + (size_t)t * 4096 + i0) = *(uint4*)&hv[0];
    *(uint4*)(pn + (size_t)t * 4096 + i0 + 8) = *(uint4*)&hv[4];
}
// logits row t (fp32 [256], hi + lo already summed by the split-K flushes) -> top-8 ids / weights (moeprep's math)
DEV void ptp_route(const float* __restrict__ logits, int ldl, const float* __restrict__ bias, int* __restrict__ ids,
                   float* __restrict__ wts, int t, int lane) {
    float bi[8], lg[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) { bi[k] = __ldg(bias + k * 32 + lane); lg[k] = __ldcg(logits + (size_t)t * ldl + k * 32 + lane); }
    float sc[8]; uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
    #pragma unroll
    for (int k = 0; k < 8; k++) sc[k] = __fdividef(1.f, 1.f + __expf(-lg[k] * 0.1767766952966369f));
    k0 = (f2ord(sc[0] + bi[0]) & 0xFFFFFF00u) | (uint32_t)(255 - (0 * 32 + lane));
    k1 = (f2ord(sc[1] + bi[1]) & 0xFFFFFF00u) | (uint32_t)(255 - (1 * 32 + lane));
    k2 = (f2ord(sc[2] + bi[2]) & 0xFFFFFF00u) | (uint32_t)(255 - (2 * 32 + lane));
    k3 = (f2ord(sc[3] + bi[3]) & 0xFFFFFF00u) | (uint32_t)(255 - (3 * 32 + lane));
    k4 = (f2ord(sc[4] + bi[4]) & 0xFFFFFF00u) | (uint32_t)(255 - (4 * 32 + lane));
    k5 = (f2ord(sc[5] + bi[5]) & 0xFFFFFF00u) | (uint32_t)(255 - (5 * 32 + lane));
    k6 = (f2ord(sc[6] + bi[6]) & 0xFFFFFF00u) | (uint32_t)(255 - (6 * 32 + lane));
    k7 = (f2ord(sc[7] + bi[7]) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
    MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
    MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
    MP_CAS(k1, k2) MP_CAS(k5, k6)
    MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
    MP_CAS(k2, k4) MP_CAS(k3, k5)
    MP_CAS(k1, k2) MP_CAS(k3, k4) MP_CAS(k5, k6)
    #pragma unroll
    for (int sft = 1; sft < 32; sft <<= 1) {
        const uint32_t o0 = __shfl_xor_sync(0xffffffffu, k7, sft), o1 = __shfl_xor_sync(0xffffffffu, k6, sft);
        const uint32_t o2 = __shfl_xor_sync(0xffffffffu, k5, sft), o3 = __shfl_xor_sync(0xffffffffu, k4, sft);
        const uint32_t o4 = __shfl_xor_sync(0xffffffffu, k3, sft), o5 = __shfl_xor_sync(0xffffffffu, k2, sft);
        const uint32_t o6 = __shfl_xor_sync(0xffffffffu, k1, sft), o7 = __shfl_xor_sync(0xffffffffu, k0, sft);
        k0 = max(k0, o0); k1 = max(k1, o1); k2 = max(k2, o2); k3 = max(k3, o3);
        k4 = max(k4, o4); k5 = max(k5, o5); k6 = max(k6, o6); k7 = max(k7, o7);
        MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
        MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
        MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
    }
    uint32_t mine = k0;
    mine = lane == 1 ? k1 : mine; mine = lane == 2 ? k2 : mine; mine = lane == 3 ? k3 : mine;
    mine = lane == 4 ? k4 : mine; mine = lane == 5 ? k5 : mine; mine = lane == 6 ? k6 : mine;
    mine = lane == 7 ? k7 : mine;
    const int e = 255 - (int)(mine & 0xFFu), owner = e & 31, slot = e >> 5;
    float sv = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const float x = __shfl_sync(0xffffffffu, sc[k], owner);
        sv = slot == k ? x : sv;
    }
    float tot = lane < 8 ? sv : 0.f;
    tot += __shfl_xor_sync(0xffffffffu, tot, 1);
    tot += __shfl_xor_sync(0xffffffffu, tot, 2);
    tot += __shfl_xor_sync(0xffffffffu, tot, 4);
    #pragma unroll
    for (int k = 0; k < 8; k++) const_cast<float*>(logits)[(size_t)t * ldl + k * 32 + lane] = 0.f;   // zero for the next call
    if (lane < 8) {
        ids[t * 8 + lane] = e;
        wts[t * 8 + lane] = __fdividef(sv, tot + 1e-15f);
    }
}
// called once by every warp except the producer (warps 0-7 after their units, warp 9 after its drains): 288 threads
DEV void ptp_tail(int T, float* out0, float* out1, int N0, int N1, int* pcnt, const float* bias, const float* gain,
                  __nv_bfloat16* pn, int* ids, float* wts, int tid, int warp, int lane, int* s_old, float* s_red) {
    ptp_bar(2, 288);
    if (tid == 0) { __threadfence(); *s_old = atomicAdd(pcnt, 1); }
    ptp_bar(2, 288);
    const int G = (int)gridDim.x, old = *s_old;
    if (T == 1) {
        if (old != G - 1) return;   // the last CTA to finish does token 0's prep
        __threadfence();
        if (warp < 8) ptp_norm(out0, N0, gain, pn, 0, tid, s_red);
        else ptp_route(out1, N1, bias, ids, wts, 0, lane);
        return;
    }
    if (tid == 0) {
        int v;
        do { asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(pcnt) : "memory"); } while (v < G);
    }
    ptp_bar(2, 288);
    const int b = (int)blockIdx.x;
    if (b < T) { if (warp < 8) ptp_norm(out0, N0, gain, pn, b, tid, s_red); }
    else if (b < T + (T + 7) / 8) {
        if (warp < 8) { const int t = (b - T) * 8 + warp; if (t < T) ptp_route(out1, N1, bias, ids, wts, t, lane); }
    }
}

template <int TN, int S>
__global__ void __launch_bounds__(320, 1)
wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,'''
rep('''template <int TN, int S>
__global__ void __launch_bounds__(320, 1)
wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,''', TAIL)
# kernel signature: the prep arguments
rep('''              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
              int* __restrict__ rsig) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;''', '''              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
              int* __restrict__ rsig, int* __restrict__ pcnt, const float* __restrict__ pbias, const float* __restrict__ pgain,
              __nv_bfloat16* __restrict__ pn, int* __restrict__ pids, float* __restrict__ pwts, int ptp) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    __shared__ int ptp_old;
    __shared__ float ptp_red[8];
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;''')
# side warp: tail before its return
rep('''        if (n2 > 0) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1);
    }
    return;
    }
    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;''', '''        if (n2 > 0) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1);
    }
    if (ptp) ptp_tail(T, out0, out1, N0, N1, pcnt, pbias, pgain, pn, pids, pwts, tid, warp, lane, &ptp_old, ptp_red);
    return;
    }
    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;''')
# consumers: tail after their units
rep('''    run(UP + r0, UP + r1);   // v271: the router row blocks first (empty without rsig)
    run(u0, u1);
}''', '''    run(UP + r0, UP + r1);   // v271: the router row blocks first (empty without rsig)
    run(u0, u1);
    if (ptp) ptp_tail(T, out0, out1, N0, N1, pcnt, pbias, pgain, pn, pids, pwts, tid, warp, lane, &ptp_old, ptp_red);
}''')
# launcher + host entries
rep('''static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {''',
    '''static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs,
                          const PtpArgs& pa) {''')
rep('''    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs);
}''', '''    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs,
               pa.cnt, pa.bias, pa.gain, pa.pn, pa.ids, pa.wts, pa.on);
}''')
old_host = s[s.index("void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,"):]
old_host = old_host[:old_host.index("\n}\n") + 3]
new_host = old_host.replace("void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,\n            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig) {",
                            "void wgemmc_p(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,\n            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig, torch::Tensor pcnt, torch::Tensor pbias, torch::Tensor pgain,\n            torch::Tensor pn, torch::Tensor pids, torch::Tensor pwts) {\n    TORCH_CHECK(x.size(0) <= 32 && N0 == 4096 && N1 == 256 && pn.size(1) == 4096, \"wgemmc_p: pooler + router at T <= 32\");\n    PtpArgs pa{pcnt.data_ptr<int>(), pbias.data_ptr<float>(), pgain.data_ptr<float>(), (__nv_bfloat16*)pn.data_ptr(), pids.data_ptr<int>(), pwts.data_ptr<float>(), 1};")
assert new_host != old_host
new_host = new_host.replace("eo, es, xr, rs);", "eo, es, xr, rs, pa);")
assert new_host.count("eo, es, xr, rs, pa);") == 6, new_host.count("eo, es, xr, rs, pa);")
orig2 = old_host.replace("eo, es, xr, rs);", "eo, es, xr, rs, PTP_NONE);")
assert orig2.count("PTP_NONE);") == 6
s = s.replace(old_host, orig2 + "\n" + new_host)
# cpp declaration + load_inline function list
m = re.search(r'void wgemmc\(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,\s*int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig\);', s)
assert m, "wgemmc cpp declaration"
s = s[:m.end()] + "\nvoid wgemmc_p(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig, torch::Tensor pcnt, torch::Tensor pbias, torch::Tensor pgain, torch::Tensor pn, torch::Tensor pids, torch::Tensor pwts);" + s[m.end():]
n = s.count('"wgemmc",')
assert n >= 1, n
s = s.replace('"wgemmc",', '"wgemmc", "wgemmc_p",', 1)

# ---- 2. Python: knob, workspace counter, call sites
rep('''_ERT = int(os.environ.get("MUSE_ERT", "0"))   # v271: T = 1 early routing (router rows first in the pooler, moeprep routes from a counter)''',
    '''_ERT = int(os.environ.get("MUSE_ERT", "0"))   # v271: T = 1 early routing (router rows first in the pooler, moeprep routes from a counter)
_PTP = int(os.environ.get("MUSE_PTP", "1"))   # v277: T <= 32 pooler-tail prep (moeprep's work inside wgemmc; no moeprep kernel)''')
rep('''        ws0 = st["ws0"][:nz + (4 if ert else 0)]   # v271: + [router counter, routed tokens] (zero at rest, last boundary)''',
    '''        ws0 = st["ws0"][:nz + 8]   # v271: + [router counter, routed tokens]; v277: + [done counter] (zero at rest, last boundary)''')
rep('''        nz = nctr + (-nctr) % 4
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]''', '''        nz = nctr + (-nctr) % 4
        assert nz + 8 <= st["ws0"].numel()
        ws0 = st["ws0"][:nz + 8]   # v277: + [done counter] for the pooler-tail prep''')
rep('''    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],
                   (_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_pc_field(T) << 8) | ((_PSS if T <= 8 else 0) << 16), rfl[:1] if ert else st["nozi"])
    else:
        pr = _gemm(st, "pr", h, torch.empty((T, D_EXPERT + 2 * N_EXPERTS), device=dev, dtype=torch.float32))  # [T, 4096 + 256 hi + 256 lo]
    ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)
    wts = torch.empty((T, TOP_K), device=dev, dtype=torch.float32)
    if _PBUF and T <= SIB_MAX_M:   # persistent MoE input / output rows (fixed, 2 MB-aligned addresses)
        moe = st["moe_buf"][:T]
        pn = st["pn_buf"][:T]
    else:
        moe = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
        pn = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)''',
    '''    ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)
    wts = torch.empty((T, TOP_K), device=dev, dtype=torch.float32)
    if _PBUF and T <= SIB_MAX_M:   # persistent MoE input / output rows (fixed, 2 MB-aligned addresses)
        moe = st["moe_buf"][:T]
        pn = st["pn_buf"][:T]
    else:
        moe = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
        pn = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    ptp = bool(_PTP and T <= GEMV_MAX_T and not ert and (T > _RIKMAX or (_MOE8 and T <= _MOE8_MAXT)) and not (_MOE8 and T == 1 and _MOE8_FUSE2 and T <= _MOE8_MAXT))
    if T <= GEMV_MAX_T and ptp:   # v277: the pooler finishes moeprep's work in its tail (last CTA at T = 1, all CTAs at T > 1)
        ext.wgemmc_p(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],
                     (_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_pc_field(T) << 8) | ((_PSS if T <= 8 else 0) << 16), st["nozi"],
                     ws0[nz + 4:nz + 8].view(torch.int32), st["router_bias"], st["g_preexp"], pn, ids, wts)
    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],
                   (_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_pc_field(T) << 8) | ((_PSS if T <= 8 else 0) << 16), rfl[:1] if ert else st["nozi"])
    else:
        pr = _gemm(st, "pr", h, torch.empty((T, D_EXPERT + 2 * N_EXPERTS), device=dev, dtype=torch.float32))  # [T, 4096 + 256 hi + 256 lo]''')
rep('''        elif True:
          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0), rfl, 132)
          if _MOE8 and T <= _MOE8_MAXT:''', '''        elif True:
          if not ptp:
            ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                        1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0), rfl, 132)
          if _MOE8 and T <= _MOE8_MAXT:''')
s = s.replace('"muse_layer_v276"', '"muse_layer_v277"').replace('"muse_layer_v276_attn"', '"muse_layer_v277_attn"')
s = s.replace('"muse_layer_v276_px"', '"muse_layer_v277_px"').replace('"muse_layer_v276_m8"', '"muse_layer_v277_m8"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
