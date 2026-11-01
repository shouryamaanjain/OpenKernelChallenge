"""v346 = v345 + bnd7: T > 32 residual boundaries with direct register loads (one CTA per token, 1024 threads up to 192
tokens, 512 above; the stream row loaded before the PDL wait, the branch after), same math as bnd5 (one pass, four
moments). keell0renz's Gluon row boundary (public) ran 2-3 us faster than bnd5 at T 128 / 256 on the H100.
usage: python dev/build_v346.py sub_v345.py sub_v346.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:90], src.count(old))
    return src.replace(old, new)


KERN = r'''
// v346: bnd7 (T > 32 boundaries, register rows: RPC tokens per CTA share every alpha / beta / gnext / gb load)
template <int NT, int RPC, bool BF>
__global__ void __launch_bounds__(NT, NT == 512 ? 2 : 1) bnd7_kernel(
        const void* __restrict__ b_, int nb, const float* __restrict__ gb, const float* __restrict__ s,
        const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ gnext,
        float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T, float eps_b, float eps_s,
        float4* __restrict__ zp, int zn4) {
    constexpr int NC = 8192 / (NT * 4);
    constexpr int EB = BF ? 2 : 4;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int t0 = blockIdx.x * RPC;
    __shared__ float wred[NT / 32][4 * RPC];
    __shared__ float tot[4 * RPC];
    float4 sv[RPC][NC], bv[RPC][NC];
    #pragma unroll
    for (int r = 0; r < RPC; r++) {
        const int t = min(t0 + r, T - 1);
        #pragma unroll
        for (int q = 0; q < NC; q++) sv[r][q] = __ldg((const float4*)(s + (size_t)t * 8192) + tid + q * NT);
    }
    PDL_WAIT(); PDL_TRIGGER();
    #pragma unroll
    for (int r = 0; r < RPC; r++) {
        const int t = min(t0 + r, T - 1);
        const float* brow = (const float*)((const char*)b_ + (size_t)t * nb * EB);
        #pragma unroll
        for (int q = 0; q < NC; q++) {
            const int e = (tid + q * NT) * 4;
            bv[r][q] = e < nb ? ldb<BF>(brow, e) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    float m[4 * RPC];
    #pragma unroll
    for (int i = 0; i < 4 * RPC; i++) m[i] = 0.f;
    #pragma unroll
    for (int q = 0; q < NC; q++) {   // sv <- alpha * s, bv <- beta * b' (b' = b * gb): pass 2 needs no alpha / beta reload
        const int e = (tid + q * NT) * 4;
        float4 g = make_float4(1.f, 1.f, 1.f, 1.f);
        if (gb) g = __ldg((const float4*)(gb + e));
        const float4 al = __ldg((const float4*)(alpha + e)), be = __ldg((const float4*)(beta + e));
        #pragma unroll
        for (int r = 0; r < RPC; r++) {
            float4& x = sv[r][q];
            float4& y = bv[r][q];
            y.x *= g.x; y.y *= g.y; y.z *= g.z; y.w *= g.w;
            m[4 * r] += y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
            x.x *= al.x; x.y *= al.y; x.z *= al.z; x.w *= al.w;
            y.x *= be.x; y.y *= be.y; y.z *= be.z; y.w *= be.w;
            m[4 * r + 1] += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            m[4 * r + 2] += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
            m[4 * r + 3] += y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
        }
    }
    #pragma unroll
    for (int i = 0; i < 4 * RPC; i++) m[i] = warp_sum(m[i]);
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < 4 * RPC; i++) wred[warp][i] = m[i];
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int i = 0; i < 4 * RPC; i++) {
            const float v = warp_sum(lane < NT / 32 ? wred[lane][i] : 0.f);
            if (lane == 0) tot[i] = v;
        }
    }
    __syncthreads();
    float rb[RPC], rs[RPC];
    #pragma unroll
    for (int r = 0; r < RPC; r++) {
        rb[r] = rsqrtf(tot[4 * r] * (1.f / 8192.f) + eps_b);
        rs[r] = rsqrtf((tot[4 * r + 1] + 2.f * rb[r] * tot[4 * r + 2] + rb[r] * rb[r] * tot[4 * r + 3]) * (1.f / 8192.f) + eps_s);
    }
    #pragma unroll
    for (int q = 0; q < NC; q++) {
        const int e = (tid + q * NT) * 4;
        const float4 gn = __ldg((const float4*)(gnext + e));
        #pragma unroll
        for (int r = 0; r < RPC; r++) {
            const int t = t0 + r;
            if (RPC > 1 && t >= T) break;
            float4 o;
            o.x = sv[r][q].x + bv[r][q].x * rb[r]; o.y = sv[r][q].y + bv[r][q].y * rb[r];
            o.z = sv[r][q].z + bv[r][q].z * rb[r]; o.w = sv[r][q].w + bv[r][q].w * rb[r];
            *(float4*)(s_out + (size_t)t * 8192 + e) = o;
            __align__(8) __nv_bfloat162 hv[2];
            hv[0] = __floats2bfloat162_rn(o.x * rs[r] * gn.x, o.y * rs[r] * gn.y);
            hv[1] = __floats2bfloat162_rn(o.z * rs[r] * gn.z, o.w * rs[r] * gn.w);
            *(uint2*)(h_out + (size_t)t * 8192 + e) = *(uint2*)hv;
        }
    }
    for (int i = blockIdx.x * NT + tid; i < zn4; i += gridDim.x * NT) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
void bnd7(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t nt) {
    const int T = s.size(0);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    const float* gbp = use_gb ? gb.data_ptr<float>() : (const float*)nullptr;
    __nv_bfloat16* hp = (__nv_bfloat16*)h_out.data_ptr();
    float4* zp = (float4*)zb.data_ptr();
    const int zn4 = (int)(zb.numel() / 4), nb = (int)b.size(1);
    const bool bfb = b.scalar_type() == at::kBFloat16;
    TORCH_CHECK(nb % 4 == 0 && nb <= 8192, "bnd7: branch width");
    const int rpc = nt >= 2048 ? 2 : 1;   // nt 2048: 1024 threads x 2 tokens per CTA
#define BND7_LAUNCH(N, R) { auto k = bfb ? bnd7_kernel<N, R, true> : bnd7_kernel<N, R, false>; \
        launch_pdl(k, dim3((T + R - 1) / R), dim3(N), 0, st, (const void*)b.data_ptr(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(), \
                   beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4); }
    if (rpc == 2) BND7_LAUNCH(1024, 2)
    else if (nt == 1024) BND7_LAUNCH(1024, 1)
    else BND7_LAUNCH(512, 1)
#undef BND7_LAUNCH
}
'''
anchor = "\n// v295: bnd6 (T > 32 boundaries, register-only rows)\n"
s = rep(s, anchor, KERN + anchor)
# C++ declaration + export
old_decl = "void bnd5(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,"
i = s.index(old_decl, s.index(old_decl) + 10)   # the second occurrence: the CPP declaration block
j = s.index(";", i)
decl = s[i:j + 1]
s = s[:j + 1] + "\n" + decl.replace("void bnd5(", "void bnd7(").replace("int64_t disc)", "int64_t nt)") + s[j + 1:]
s = rep(s, '"bnd4", "bnd5", "lts_run"', '"bnd4", "bnd5", "bnd7", "lts_run"')
# dispatch
s = rep(s, """        ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))   # v329: bnd6 removed""",
        """        if _BND7 and _bnd7_nt(T):   # v346
            ext.bnd7(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], _bnd7_nt(T))
        else:
            ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))   # v329: bnd6 removed""")
s = rep(s, """        ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2 * _BND5_TPC1)   # v329: bnd6 removed""",
        """        if _BND7 and _bnd7_nt(T):   # v346
            ext.bnd7(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, _bnd7_nt(T))
        else:
            ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2 * _BND5_TPC1)   # v329: bnd6 removed""")
s = rep(s, """_BND5 = int(os.environ.get("MUSE_BND5", "1"))""",
        """_BND7 = int(os.environ.get("MUSE_BND7", "1"))   # v346: T > 32 boundaries on bnd7 (register rows) instead of bnd5
_BND7_NT = int(os.environ.get("MUSE_BND7_NT", "0"))   # v346: threads per token (0: 1024 up to 132 tokens, 512 to 264, bnd5 above)


def _bnd7_nt(T):   # one wave: 1024 threads up to 132 tokens, 512 (2 CTAs / SM) up to 264, bnd5 above (2048: 2 tokens / CTA, slower)
    return _BND7_NT if _BND7_NT else (1024 if T <= 132 else 512 if T <= 264 else 0)


_BND5 = int(os.environ.get("MUSE_BND5", "1"))""")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
