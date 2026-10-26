"""v136 = v134 with the split reordered so nothing on the attention side waits on a last-CTA protocol:
qkv_a (proj kernels, 1280 rows, bf16) -> gate GEMV (wgemmc on the gate rows, fp32 into a zero-at-rest accumulator,
its own grid, all weight stages issued before its dependency wait; its trigger comes after that wait, so everything
launched after it starts once qkv_a is complete) -> attention (nogate; NO dependency wait at the start: q, k, v are
two kernels back and complete; griddepcontrol.wait at the end only, so it completes after the gate GEMV) -> gate_apply
(og = bf16(attn x sigmoid(gate)), waits for the attention) -> o-proj.
v134's H100 timeline (d1 sliding): the gate kernel's last-CTA epilogue (fence + counter + wait + gating) ended 6 us
after the attention; here the gate is complete when the gate GEMV grid completes."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v134.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v136.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v136"
src = open(SRC).read()
OLDTAG = re.search(r'"muse_layer_(v\d+)_moe"', src).group(1)


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:140])
    return s.replace(old, new)


# ---- wgemmc with a grid size (new entry point wgemmcg) + gate_apply
src = rep(src, """template <int TN, int S>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x) {""",
          """template <int TN, int S>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int grid = 132) {""")
src = rep(src, """    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x);""",
          """    launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x);""")
GA = r'''
// gate GEMV on its own grid (no zeroing, all stages before the dependency wait)
void wgemmcg(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor acc, int64_t grid) {
    const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();
    const __nv_bfloat16* xr = (const __nv_bfloat16*)x.data_ptr();
    int T = x.size(0), K = x.size(1), N = acc.size(1);
    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, TN);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* o = acc.data_ptr<float>();
    if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o, o, T, N, K, N, 1, nullptr, 0, 10, eo, es, xr, (int)grid);
    else if (TN == 16) wgemmc_launch<16, 10>(xm, wp, o, o, T, N, K, N, 1, nullptr, 0, 10, eo, es, xr, (int)grid);
    else if (TN == 24) wgemmc_launch<24, 10>(xm, wp, o, o, T, N, K, N, 1, nullptr, 0, 10, eo, es, xr, (int)grid);
    else wgemmc_launch<32, 10>(xm, wp, o, o, T, N, K, N, 1, nullptr, 0, 10, eo, es, xr, (int)grid);
}
// og = bf16(attn x sigmoid(gate)); waits for the attention (which waited for the gate GEMV before completing)
__global__ void __launch_bounds__(256) gate_apply_kernel(const __nv_bfloat16* __restrict__ attn, const float* __restrict__ g,
                                                         __nv_bfloat16* __restrict__ og, int n4) {
    PDL_TRIGGER();
    PDL_WAIT();
    for (int q = blockIdx.x * 256 + threadIdx.x; q < n4; q += gridDim.x * 256) {
        const float4 gv = __ldcg(reinterpret_cast<const float4*>(g) + q);
        const uint2 av = __ldcg(reinterpret_cast<const uint2*>(attn) + q);
        const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.x));
        const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.y));
        __align__(8) __nv_bfloat162 o[2];
        o[0] = __floats2bfloat162_rn(a01.x / (1.f + __expf(-gv.x)), a01.y / (1.f + __expf(-gv.y)));
        o[1] = __floats2bfloat162_rn(a23.x / (1.f + __expf(-gv.z)), a23.y / (1.f + __expf(-gv.w)));
        *reinterpret_cast<uint2*>(og + 4 * (size_t)q) = *reinterpret_cast<uint2*>(o);
    }
}
void gate_apply(torch::Tensor attn, torch::Tensor g, torch::Tensor og) {
    const int n4 = (int)(attn.numel() / 4);
    const int grid = std::max(1, std::min(32, (n4 + 255) / 256));
    launch_pdl(gate_apply_kernel, dim3(grid), dim3(256), 0, at::cuda::getCurrentCUDAStream(),
               (const __nv_bfloat16*)attn.data_ptr(), g.data_ptr<float>(), (__nv_bfloat16*)og.data_ptr(), n4);
}
'''
anchor = "\n\nvoid boundary1(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain,"
assert src.count(anchor) == 1
src = src.replace(anchor, "\n" + GA + anchor)
src = rep(src, """void wgemmg(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor acc, torch::Tensor attn, torch::Tensor og, torch::Tensor cnt, int64_t grid);""",
          """void wgemmg(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor acc, torch::Tensor attn, torch::Tensor og, torch::Tensor cnt, int64_t grid);
void wgemmcg(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor acc, int64_t grid);
void gate_apply(torch::Tensor attn, torch::Tensor g, torch::Tensor og);""")
src = rep(src, '''functions=["wgemmc", "wgemmg", "wgemm",''', '''functions=["wgemmc", "wgemmg", "wgemmcg", "gate_apply", "wgemm",''')

# ---- attention (q_len 1 kernel): nogate -> no wait at the start, a wait before the first exit
k0 = src.index("__global__ void __launch_bounds__(NTHR, 2) attn_kernel(")
k1 = src.index("\n}\n", src.index("  if (s_flag[0] == 0) return;", k0))
kern = src[k0:k1]
kern = rep(kern, """    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel""",
           """    if (!p.nogate) asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
    // (nogate: q, k, v are two kernels back and complete -- the gate GEMV triggers after its own wait -- and this
    // grid waits for the gate GEMV before it may complete, below)""")
kern = rep(kern, """  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(""", """  if (p.nogate) asm volatile("griddepcontrol.wait;" ::: "memory");   // complete only after the gate GEMV
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(""")
src = src[:k0] + kern + src[k1:]

# ---- kernel_fn
src = rep(src, """    if T <= GEMV_MAX_T and qsplit:
        attn_pre = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)""",
          """    if T <= GEMV_MAX_T and qsplit:
        attn_pre = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)
        # the gate rows: right after qkv_a, on a grid that leaves one SM per attention CTA (the attention launches when
        # every gate CTA has passed its dependency wait, i.e. once qkv_a is complete)
        ext.wgemmcg(*st["gate_c"], data["attn_input"], gacc, max(32, min(_QGRID, 132 - B * Ka * Ca)))""")
src = rep(src, """    if T <= GEMV_MAX_T and qsplit:
        # the gate CTAs must all start while the attention runs: leave the attention's SMs (2 CTAs per SM) alone
        n_att = B * Ka * Ca
        ext.wgemmg(*st["gate_c"], data["attn_input"], gacc, attn_pre, og, gcnt, max(32, min(_QGRID, 132 - n_att)))""",
          """    if T <= GEMV_MAX_T and qsplit:
        ext.gate_apply(attn_pre, gacc, og)""")
src = re.sub(r'"muse_layer_%s(_attn|_moe|_pj)?"' % OLDTAG, lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
