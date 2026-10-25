"""v91 = v90 + discard.global.L2 of dead intermediates so their dirty lines are not written back while the next GEMM
streams (T=256: the pooler GEMM ran 31.2 us alone, 39.0 us after o-proj + boundary1 left ~21 MB dirty in L2):
boundary1 discards the o-proj output rows it consumed; moeprep discards the pooler output rows and h (the pooler
GEMM's input, dead by then)."""
import sys
src = open(sys.argv[1]).read()
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (old[:100], src.count(old))
    src = src.replace(old, new)
rep("""__global__ void boundary1_kernel(const float* __restrict__ a, const float* __restrict__ s,""",
    """// dead data: invalidate the 128-byte L2 line at p without writing it back (p 128-byte aligned)
__device__ __forceinline__ void l2_discard(const void* p) { asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory"); }
__global__ void boundary1_kernel(const float* __restrict__ a, const float* __restrict__ s,""")
rep("""    const float ra = rsqrtf(block_sum(ss, sh) * (1.f / 8192.f) + 1e-8f);
    float ss2 = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        sv[k] = al[k] * sv[k] + be[k] * (av[k] * ra);""", """    const float ra = rsqrtf(block_sum(ss, sh) * (1.f / 8192.f) + 1e-8f);
    if ((threadIdx.x & 3) == 0) l2_discard(ar);   // every thread's a values are in registers (block_sum barrier)
    float ss2 = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        sv[k] = al[k] * sv[k] + be[k] * (av[k] * ra);""")
rep("""__global__ void __launch_bounds__(512) moeprep_kernel(const float* __restrict__ p, int ldp, const float* __restrict__ logits,
        int ldl, int lo_off, const float* __restrict__ bias, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn,
        int* __restrict__ ids, float* __restrict__ wts, int T) {""", """__global__ void __launch_bounds__(512) moeprep_kernel(const float* __restrict__ p, int ldp, const float* __restrict__ logits,
        int ldl, int lo_off, const float* __restrict__ bias, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn,
        int* __restrict__ ids, float* __restrict__ wts, int T, const __nv_bfloat16* __restrict__ hdead) {""")
rep("""        const float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
        __align__(16) __nv_bfloat162 hv[4];""", """        const float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
        // dead after this: the pooler output rows (values in registers past the block_sum barrier) and h (the pooler's input)
        if ((tid & 3) == 0) l2_discard(pr);
        if (hdead && tid < 128) l2_discard(hdead + (size_t)t * 8192 + tid * 64);
        __align__(16) __nv_bfloat162 hv[4];""")
# host: moeprep gets h (or an empty tensor)
i = src.index("void moeprep(")
j = src.index("{", i)
sig = src[i:j]
print(sig)
open(sys.argv[2], "w").write(src)
src = open(sys.argv[2]).read()
old_sig = """void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route)"""
assert src.count(old_sig) == 2, src.count(old_sig)
src = src.replace(old_sig, """void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead)""")
old = """        (__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), (int)T);
}"""
assert src.count(old) == 1
src = src.replace(old, """        (__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), (int)T,
        hdead.numel() ? (const __nv_bfloat16*)hdead.data_ptr() : (const __nv_bfloat16*)nullptr);
}""")
for old in ["""ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1)""",
            """ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0)""",
            """ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1)"""]:
    assert src.count(old) == 1, old
    src = src.replace(old, old[:-1] + ", h)")
src = src.replace("muse_layer_v90", "muse_layer_v91")
open(sys.argv[2], "w").write(src)
print("ok")
