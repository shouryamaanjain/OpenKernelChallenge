"""v133 = v132 + split qkv for q_len-1 layers (T <= 32): the attention no longer waits for the output gate's 1024 rows.
Kernel order: qkv_a (q, k, v rows: 1280 x 8192, wgemmc into fp32) -> attention (q_len 1, NO gate: writes the
normalized pre-gate rows) -> wgemmg (gate rows 1024 x 8192: launched when the attention starts, streams its weights
while the attention runs; the LAST CTA to finish waits for the attention (griddepcontrol.wait) and writes
og = bf16(attn x sigmoid(gate))) -> o-proj (prefetches its weights on the SMs the gate CTAs leave) -> ...
Before: the attention started after all 2304 qkv rows (28 MB) and its ~5-8 us of latency sat on the critical path
(H100 d1 timeline: qkv end 11.8, attention end 19.6, o-proj end 23.9 us; o-proj weights in by ~18).
Knob: MUSE_QSPLIT (1 = on for q_len 1, T <= 32)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v132.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v133.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v133"
src = open(SRC).read()
OLDTAG = re.search(r'"muse_layer_(v\d+)_moe"', src).group(1)


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:140])
    return s.replace(old, new)


# ------------------------------------------------------------------ main module: wgemmg
KERN = r'''
// ---------------------------------------------------------------------------------------------
// Gate GEMV + gating (wgemmg): the wgemmc schedule on the gate rows, WITHOUT any dependency wait (its input is the
// layer input; it runs while the attention does), then the last CTA to finish (fence + counter) waits for the
// attention grid (griddepcontrol.wait) and writes og = bf16(attn x sigmoid(gate)) for all T x 1024 values.
// acc: fp32 [T, 1024] gate accumulator (zero at rest), cnt: int counter (zero at rest; the last CTA resets it).
// ---------------------------------------------------------------------------------------------
template <int TN, int S>
__global__ void __launch_bounds__(320, 1)
wgemmg_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ acc,
              int T, int N, int K, const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
              const __nv_bfloat16* __restrict__ attn, __nv_bfloat16* __restrict__ og, int* __restrict__ cnt) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    __shared__ int s_last;
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = CT_SLOT + BBYTES;
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    unsigned char* fl = (unsigned char*)(empty + S);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }
        mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (lane == 0) {
            PDL_TRIGGER();   // the o-proj may launch (it waits for this grid)
            const int npre = nu < S ? nu : S;
            for (int i = 0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
                tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, ((u0 + i) % KC) * 64, 0, fb);
            }
            for (int i = npre; i < nu; i++) {
                const int slot = i % S;
                mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
                const int u = u0 + i, kc = u % KC;
                const uint32_t fb = smem_u32(&full[slot]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);
                tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);
            }
        }
    } else if (warp == 9) {
        // escapes of every tile, split evenly over the grid (exact products), then the staged split-K flushes
        const int etot = esc_off[U];
        const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);
        for (int e = e0 + lane; e < e1; e += 32) {
            const int4 r = esc[e];
            const int row = r.x, k = r.y;
            const float dv = __int_as_float(r.z) - __int_as_float(r.w);
            for (int t = 0; t < T; t++) red_add(acc + (size_t)t * N + row, dv * __bfloat162float(x[(size_t)t * K + k]));
        }
        if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, acc, acc, T, N, 1, lane);
        __threadfence();   // this warp's adds before the CTA's completion count
    } else {
        const int wg = warp >> 2, wi = warp & 3;
        float d[TN / 2];
        #pragma unroll
        for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
        int nf = 0;
        auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
        uint32_t A0[4][4], A1[4][4];
        auto step = [&](uint32_t (&A)[4][4], int ii, int i0) {
            const int slot = ii % S;
            mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);
            const unsigned char* tp = smem + slot * STG;
            ct_decode(tp, warp, lane, A);
            const uint32_t b0 = smem_u32(tp + CT_SLOT);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
            wg_commit();
            wg_wait<1>();
            if (ii > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));
        };
        int i = 0;
        for (int u = u0; u < u1;) {
            const int rb = u / KC;
            const int seg_end = min(u1, (rb + 1) * KC);
            const int i0 = i;
            for (; u + 1 < seg_end; u += 2, i += 2) { step(A0, i, i0); step(A1, i + 1, i0); }
            if (u < seg_end) { step(A0, i, i0); ++u; ++i; }
            wg_wait<0>();
            if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
            flush(rb);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last = atomicAdd(cnt, 1) == (int)gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();      // every CTA's gate partial sums are visible (their fence before their count)
    PDL_WAIT();           // the attention (previous grid) is complete: its rows are visible
    const int n4 = T * N / 4;
    for (int q = tid; q < n4; q += blockDim.x) {
        const float4 g = __ldcg(reinterpret_cast<const float4*>(acc) + q);
        const uint2 av = __ldcg(reinterpret_cast<const uint2*>(attn) + q);
        const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.x));
        const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.y));
        __align__(8) __nv_bfloat162 o[2];
        o[0] = __floats2bfloat162_rn(a01.x / (1.f + __expf(-g.x)), a01.y / (1.f + __expf(-g.y)));
        o[1] = __floats2bfloat162_rn(a23.x / (1.f + __expf(-g.z)), a23.y / (1.f + __expf(-g.w)));
        *reinterpret_cast<uint2*>(og + 4 * (size_t)q) = *reinterpret_cast<uint2*>(o);
        reinterpret_cast<float4*>(acc)[q] = make_float4(0.f, 0.f, 0.f, 0.f);   // zero at rest
    }
    if (tid == 0) *cnt = 0;
}
template <int TN, int S>
static void wgemmg_launch(const CUtensorMap& xm, const unsigned char* wpk, float* acc, int T, int N, int K, const int* eo,
                          const int4* es, const __nv_bfloat16* x, const __nv_bfloat16* attn, __nv_bfloat16* og, int* cnt, int grid) {
    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + fl_bytes<TN>() + 1024;
    auto k = wgemmg_kernel<TN, S>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, acc, T, N, K, eo, es, x, attn, og, cnt);
}
void wgemmg(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor acc, torch::Tensor attn,
            torch::Tensor og, torch::Tensor cnt, int64_t grid) {
    const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();
    const __nv_bfloat16* xr = (const __nv_bfloat16*)x.data_ptr();
    int T = x.size(0), K = x.size(1), N = acc.size(1);
    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, TN);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    const __nv_bfloat16* ap = (const __nv_bfloat16*)attn.data_ptr();
    __nv_bfloat16* op = (__nv_bfloat16*)og.data_ptr();
    float* accp = acc.data_ptr<float>();
    int* cp = cnt.data_ptr<int>();
    if (TN == 8) wgemmg_launch<8, 10>(xm, wp, accp, T, N, K, eo, es, xr, ap, op, cp, (int)grid);
    else if (TN == 16) wgemmg_launch<16, 10>(xm, wp, accp, T, N, K, eo, es, xr, ap, op, cp, (int)grid);
    else if (TN == 24) wgemmg_launch<24, 10>(xm, wp, accp, T, N, K, eo, es, xr, ap, op, cp, (int)grid);
    else wgemmg_launch<32, 10>(xm, wp, accp, T, N, K, eo, es, xr, ap, op, cp, (int)grid);
}
'''
anchor = "\n\nvoid boundary1(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain,"
assert src.count(anchor) == 1
src = src.replace(anchor, "\n" + KERN + anchor)
src = rep(src, """void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);""",
          """void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);
void wgemmg(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor acc, torch::Tensor attn, torch::Tensor og, torch::Tensor cnt, int64_t grid);""")
src = rep(src, '''functions=["wgemmc", "wgemm",''', '''functions=["wgemmc", "wgemmg", "wgemm",''')

# ------------------------------------------------------------------ attention: nogate (q_len 1 kernel)
src = rep(src, "  int B, Hq, Hkv, qkv_stride, max_pages, page_shift, window, rope, K, ngrp, pt_prefetch;",
          "  int B, Hq, Hkv, qkv_stride, max_pages, page_shift, window, rope, K, ngrp, pt_prefetch;\n  int nogate;   // layer: the gate is applied later (wgemmg): write the normalized rows, no gate staging")
src = rep(src, """    const size_t grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    for (int k = tid; k < nmine * 8; k += NTHR)
      qkv_stage(smem_u32(gs + k * 16), p, grow + (rank + C * (k >> 3)) * 64 + (k & 7) * 8);""",
          """    const size_t grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    if (!p.nogate)
      for (int k = tid; k < nmine * 8; k += NTHR)
        qkv_stage(smem_u32(gs + k * 16), p, grow + (rank + C * (k >> 3)) * 64 + (k & 7) * 8);""")
src = rep(src, """  for (int k = tid; k < nmine * 32; k += NTHR) {   // gates -> sigmoid (f16), off the merge's critical path
    const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);
    reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),
                                                          rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));
  }""", """  for (int k = tid; k < nmine * 32; k += NTHR) {   // gates -> sigmoid (f16), off the merge's critical path
    if (p.nogate) { reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(1.f, 1.f); continue; }
    const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);
    reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),
                                                          rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));
  }""")
# attn_run: flag bit 1 << 20 = nogate
m = re.search(r"  p\.pt_prefetch = ([^;]*);\n", src)
assert m, "pt_prefetch assignment"
print("pt_prefetch:", m.group(0).strip())
src = src.replace(m.group(0), m.group(0) + "  p.nogate = (pt_prefetch >> 20) & 1;\n", 1)

# ------------------------------------------------------------------ prepare: split compressed qkv
src = rep(src, '''        "qkv_c": _ct_compress(weights["qkv_gate"].contiguous()),''',
          '''        "qkv_c": _ct_compress(weights["qkv_gate"].contiguous()),
        "qkva_c": _ct_compress(weights["qkv_gate"][:1280].contiguous()),   # q, k, v rows
        "gate_c": _ct_compress(weights["qkv_gate"][1280:].contiguous()),   # output gate rows''')

# ------------------------------------------------------------------ kernel_fn
src = rep(src, """        a, p, logits, f = (t.view(T, -1) for t in (a, p, logits, f))
        qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
        _pj_qkv(st, data["attn_input"], qkv_bf)""", """        a, p, logits, f = (t.view(T, -1) for t in (a, p, logits, f))
        qsplit = _QSPLIT and L == 1
        if qsplit:
            # split qkv: q, k, v rows (fp32 accumulator, zero at rest: cleared by the last boundary through ws0), the
            # gate rows later (wgemmg, concurrent with the attention)
            qa_n, g_n = T * 1280, T * 1024
            nz2 = nz + qa_n + g_n + 4
            assert nz2 <= st["ws0"].numel()
            ws0 = st["ws0"][:nz2]
            counter = ws0[:nctr].view(torch.int32)
            qkv_bf = ws0[nz:nz + qa_n].view(T, 1280)
            gacc = ws0[nz + qa_n:nz + qa_n + g_n].view(T, 1024)
            gcnt = ws0[nz + qa_n + g_n:nz2].view(torch.int32)
            ext.wgemmc(*st["qkva_c"], data["attn_input"], qkv_bf, qkv_bf, 1280, 1280, 1, _NOZERO[0], 0)
        else:
            qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
            _pj_qkv(st, data["attn_input"], qkv_bf)""")
src = rep(src, """    gpart = torch.empty(max(1, B * Ka * L * 16 * 68 if Ka > 1 else 1), dtype=torch.float32, device=dev)
    og = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)""", """    gpart = torch.empty(max(1, B * Ka * L * 16 * 68 if Ka > 1 else 1), dtype=torch.float32, device=dev)
    og = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)
    if T <= GEMV_MAX_T and qsplit:
        attn_pre = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)""")
src = rep(src, """                         | (2048 if (headf and _A_DEEP_HEADF) else 0), cfg["sm_scale"] * cfg["qk_scale_factor"])
    if T <= GEMV_MAX_T:""", """                         | (2048 if (headf and _A_DEEP_HEADF) else 0)
                         | ((1 << 20) if (T <= GEMV_MAX_T and qsplit) else 0), cfg["sm_scale"] * cfg["qk_scale_factor"])
    if T <= GEMV_MAX_T and qsplit:
        # the gate CTAs must all start while the attention runs: leave the attention's SMs (2 CTAs per SM) alone
        n_att = B * Ka * Ca
        ext.wgemmg(*st["gate_c"], data["attn_input"], gacc, attn_pre, og, gcnt, max(32, min(_QGRID, 132 - (n_att + 1) // 2)))
    if T <= GEMV_MAX_T:""")
# the attention writes attn_pre instead of og when split
src = rep(src, """                         data["k_scale"], data["v_scale"], st["inv_freq"], gpart, counter, og, B, L, 16, 2,""",
          """                         data["k_scale"], data["v_scale"], st["inv_freq"], gpart, counter,
                         attn_pre if (T <= GEMV_MAX_T and qsplit) else og, B, L, 16, 2,""")
src = rep(src, "_ODELAY = 0   #", """_QSPLIT = int(os.environ.get("MUSE_QSPLIT", "1"))   # q_len 1, T <= 32: qkv split (gate rows concurrent with the attention)
_QGRID = int(os.environ.get("MUSE_QGRID", "132"))   # wgemmg CTAs
_ODELAY = 0   #""")
src = re.sub(r'"muse_layer_%s(_attn|_moe|_pj)?"' % OLDTAG, lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
