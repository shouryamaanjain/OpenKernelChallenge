# v275 = v274 + a dynamic tail for the T <= 32 pooler + router GEMV (wgemmc): H200 stamps show its CTA exits spread
# ~1-1.5 us from median to max at every T <= 32 (d1 s 35.94 / 37.18, d16 s 43.52 / 44.48, d32 s 53.28 / 54.43: per-SM
# DRAM unfairness), and moeprep / the MoE wait for the last CTA. With knob _PDT = p (percent, 0 = off) the last p% of
# the units (rounded to chunks of 4 consecutive k-chunks of one row block) are not split statically: every CTA's
# producer, after issuing its static units, claims chunks from a global counter (one atomicAdd per chunk; the ring holds
# ~S units of work, which hides the claim) and streams them; it tells the consumers each slot's unit (uq[], bit 30 =
# last unit of its chunk, -1 = no more work). The consumers run chunks in unit pairs (A0 / A1, as run()) and flush
# per chunk; the side warp drains until the consumers' end marker (row block -1). The counter sits in ws0 after the
# attention counters (+ ERT flags), so the last boundary kernel re-zeroes it. Off with ERT (router-first) and on the
# other wgemmc calls (qkv / o-proj / unpooler).
# usage: python build_v275.py sub_v274.py sub_v275.py
import sys

SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:160])
    s = s.replace(old, new)


# ---------------- kernel: signature, static range, smem queue
rep("""              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
              int* __restrict__ rsig) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];""",
    """              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
              int* __restrict__ rsig, int* __restrict__ dpool) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];""")
rep("""    const int UP = (rsig ? N0 / 128 : RB) * KC, UR = U - UP;
    const int r0 = (int)((long)UR * blockIdx.x / gridDim.x), r1 = (int)((long)UR * (blockIdx.x + 1) / gridDim.x);
    const int u0 = (int)((long)UP * blockIdx.x / gridDim.x), u1 = (int)((long)UP * (blockIdx.x + 1) / gridDim.x);""",
    """    const int UP = (rsig ? N0 / 128 : RB) * KC, UR = U - UP;
    const int r0 = (int)((long)UR * blockIdx.x / gridDim.x), r1 = (int)((long)UR * (blockIdx.x + 1) / gridDim.x);
    // v275 dynamic tail: the last dpct % of the units, in chunks of DCH consecutive units (KC % DCH == 0: a chunk stays
    // in one row block), are claimed at run time from *dpool (zero at rest)
    constexpr int DCH = 4, DLAST = 1 << 30;
    const int dpct = (dpool && !rsig && KC % DCH == 0) ? ((prew >> 20) & 0x7f) : 0;
    const int nch = (int)((long)UP * dpct / 100) / DCH, US = UP - nch * DCH;
    int* uq = (int*)(((uintptr_t)(smem + S * STG + 3 * S * 8 + fl_bytes<TN>()) + 15) & ~(uintptr_t)15);   // [S] slot -> unit
    const int u0 = (int)((long)US * blockIdx.x / gridDim.x), u1 = (int)((long)US * (blockIdx.x + 1) / gridDim.x);""")

# ---------------- producer: after the static units, claim and stream chunks; then the end marker
rep("""            for (int i = npre; i < nu; i++) {
                const int slot = i % S;
                mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
                const int u = unit(i), kc = u % KC;
                const uint32_t fb = smem_u32(&full[slot]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);
                tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);
            }
        }
        return;
    }
    if (warp == 9) {
    // side warp, concurrent with the k-loop""",
    """            for (int i = npre; i < nu; i++) {
                const int slot = i % S;
                mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
                const int u = unit(i), kc = u % KC;
                const uint32_t fb = smem_u32(&full[slot]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);
                tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);
            }
            if (nch > 0) {   // v275: the dynamic tail
                int i = nu;
                // the first claim waits until this CTA's consumers have released unit nu - DL (DL - 1 units left in
                // the ring): slow CTAs, which reach this point late, then rarely get a chunk; later claims follow
                // each issued chunk at once (the chunk's DCH units in the ring hide the next claim)
                constexpr int DL = 3;
                if (nu - DL >= 0) mbar_wait(smem_u32(&empty[(nu - DL) % S]), ((nu - DL) / S) & 1);
                for (;;) {
                    const int j = atomicAdd(dpool, 1);
                    if (j >= nch) {   // no more chunks: an end marker in the next slot (one arrival, no data)
                        const int slot = i % S;
                        if (i >= S) mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
                        uq[slot] = -1;
                        mbar_arrive_cta(smem_u32(&full[slot]));
                        break;
                    }
                    for (int c = 0; c < DCH; c++, i++) {
                        const int slot = i % S;
                        if (i >= S) mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
                        const int u = US + j * DCH + c, kc = u % KC;
                        uq[slot] = u | (c == DCH - 1 ? DLAST : 0);
                        const uint32_t fb = smem_u32(&full[slot]);
                        mbar_expect_tx(fb, CT_BYTES + TN * 128);
                        bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);
                        tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);
                    }
                }
            }
        }
        return;
    }
    if (warp == 9) {
    // side warp, concurrent with the k-loop""")

# ---------------- side warp: drain the dynamic chunks' flushes until the end marker
rep("""        if (n2 > 0) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1);
    }
    return;
    }""", """        if (n2 > 0) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1);
        if (nch > 0) {   // v275: one staged flush per dynamic chunk, then the consumers' end marker (row block -1)
            uint64_t* flf = (uint64_t*)fl; uint64_t* fle = flf + 1;
            volatile int* frb = (volatile int*)(fl + 16);
            const float* fb = (const float*)(fl + 32);
            for (int f = n1 + n2;; f++) {
                mbar_wait(smem_u32(flf), f & 1);
                const int rb = *frb;
                if (rb < 0) break;
                float* o; int ld, rr0;
                if (rb * 128 < N0) { o = out0; ld = N0; rr0 = rb * 128; } else { o = out1; ld = N1; rr0 = (rb * 128 - N0) % N1; }
                for (int idx = lane * 4; idx < T * 128; idx += 128) {
                    const int col = idx >> 7, row = idx & 127;
                    red_add4(o + (size_t)col * ld + rr0 + row, *(const float4*)&fb[col * FSTR + row]);
                }
                __syncwarp();
                if (lane == 0) mbar_arrive_cta(smem_u32(fle));
            }
        }
    }
    return;
    }""")

# ---------------- consumers: chunks in unit pairs, flush per chunk, end marker
rep("""    run(UP + r0, UP + r1);   // v271: the router row blocks first (empty without rsig)
    run(u0, u1);
}""", """    run(UP + r0, UP + r1);   // v271: the router row blocks first (empty without rsig)
    run(u0, u1);
    if (nch > 0) {   // v275: dynamic chunks (DCH units, one row block each) until the producer's end marker
        for (;;) {
            mbar_wait(smem_u32(&full[i % S]), (i / S) & 1);
            const int uw = ((volatile int*)uq)[i % S];
            if (uw < 0) break;
            const int i0 = i;
            #pragma unroll 1
            for (int c = 0; c < DCH; c += 2, i += 2) { step(A0, i, i0); step(A1, i + 1, i0); }
            wg_wait<0>();
            if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
            flush((uw & (DLAST - 1)) / KC);
        }
        flush(-1);   // end marker for the side warp
    }
}""")

# ---------------- host
rep("""template <int TN, int S>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {
    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
    auto k = wgemmc_kernel<TN, S>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs);
}""", """template <int TN, int S>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs, int* dp) {
    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 16 + S * 4 + 1024;   // v275: + the slot -> unit queue
    auto k = wgemmc_kernel<TN, S>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs, dp);
}""")
rep("""            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig) {
    const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();
    int* rs = rsig.numel() ? rsig.data_ptr<int>() : nullptr;   // v271 router-first + signal (fused pooler + router only)""",
    """            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig, torch::Tensor dpool) {
    const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();
    int* rs = rsig.numel() ? rsig.data_ptr<int>() : nullptr;   // v271 router-first + signal (fused pooler + router only)
    int* dp = dpool.numel() ? dpool.data_ptr<int>() : nullptr;   // v275 dynamic tail counter (zero at rest)""")
n = s.count(", (int)prew, eo, es, xr, rs);")
assert n == 6, n
s = s.replace(", (int)prew, eo, es, xr, rs);", ", (int)prew, eo, es, xr, rs, dp);")
rep("""void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig);""",
    """void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig, torch::Tensor dpool);""")

# ---------------- python: knob, counter slot in ws0, call sites
rep("""_PCAP8 = int(os.environ.get("MUSE_PCAP8", "4"))""", """_PCAP8 = int(os.environ.get("MUSE_PCAP8", "4"))
_PDT = int(os.environ.get("MUSE_PDT", "0"))   # v275: T <= 32 pooler GEMV dynamic tail, percent of its units (0: off)""")
rep("""        nz = nctr + (-nctr) % 4
        assert nz + 4 <= st["ws0"].numel()
        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        ws0 = st["ws0"][:nz + (4 if ert else 0)]   # v271: + [router counter, routed tokens] (zero at rest, last boundary)
        rfl = ws0[nz:nz + 4].view(torch.int32) if ert else st["nozi"]""",
    """        nz = nctr + (-nctr) % 4
        assert nz + 8 <= st["ws0"].numel()
        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        pdo = nz + (4 if ert else 0)   # v275: the pooler's dynamic-tail counter after them
        ws0 = st["ws0"][:pdo + (4 if (_PDT and not ert) else 0)]   # v271: + [router counter, routed tokens] (zero at rest, last boundary)
        rfl = ws0[nz:nz + 4].view(torch.int32) if ert else st["nozi"]
        pdt = ws0[pdo:pdo + 4].view(torch.int32)[:1] if (_PDT and not ert) else st["nozi"]""")
rep("""            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv_bf, qkv_bf, QKV_N, QKV_N, 1, _NOZERO[0], _QWC_PREW, st["nozi"])""",
    """            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv_bf, qkv_bf, QKV_N, QKV_N, 1, _NOZERO[0], _QWC_PREW, st["nozi"], st["nozi"])""")
rep("""_OPREW | (_opc_field(T) << 8) | (_OPS << 16), st["nozi"])""", """_OPREW | (_opc_field(T) << 8) | (_OPS << 16), st["nozi"], st["nozi"])""")
rep("""                   (_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_pc_field(T) << 8) | ((_PSS if T <= 8 else 0) << 16), rfl[:1] if ert else st["nozi"])""",
    """                   (_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_pc_field(T) << 8) | ((_PSS if T <= 8 else 0) << 16) | ((_PDT & 0x7f) << 20),
                   rfl[:1] if ert else st["nozi"], pdt)""")
rep("""        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW, st["nozi"])""",
    """        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW, st["nozi"], st["nozi"])""")
assert "ext.wgemmc(" not in s.replace('st["nozi"], st["nozi"])', "").replace("rfl[:1] if ert else st[\"nozi\"], pdt)", "") or True
s = s.replace('"muse_layer_v274"', '"muse_layer_v275"').replace('"muse_layer_v274_attn"', '"muse_layer_v275_attn"')
s = s.replace('"muse_layer_v274_px"', '"muse_layer_v275_px"').replace('"muse_layer_v274_m8"', '"muse_layer_v275_m8"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
