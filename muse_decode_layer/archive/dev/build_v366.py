"""v366 = v363 + PBR in wgemmc (the 12-bit GEMV of the T <= 32 pooler): the side warp folds the escape corrections of
its OWN units (esc_off is per unit) into a smem buffer per row-block segment and bulk-reduces it to global early
(cp.reduce.async.bulk .add.f32, one 512 B op per token column), and drains the consumers' staged split-K partial sums
the same way, instead of T scalar red.adds per escape and 32 red.add.v4 per token column. Local ablation (H100): escapes
+ drains cost 1.4 us at d16 and 3.4 us at d32 on the pooler. Knob _PBR (1 = T > 8, 2 = all T; prew bit 23).
usage: python3 dev/build_v366.py sub_v363.py sub_v366.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rp("""    __syncwarp();
    PDL_WAIT();
    for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int n1 = nr > 0 ? (UP + r1 - 1) / KC - (UP + r0) / KC + 1 : 0, n2 = u1 > u0 ? (u1 - 1) / KC - u0 / KC + 1 : 0;
""", """    __syncwarp();
    PDL_WAIT();
    for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int n1 = nr > 0 ? (UP + r1 - 1) / KC - (UP + r0) / KC + 1 : 0, n2 = u1 > u0 ? (u1 - 1) / KC - u0 / KC + 1 : 0;
    if (prew & (1 << 23)) {   // v366 PBR: own-unit escapes folded per segment + bulk reductions (cp.reduce.async.bulk)
        uint64_t* flf = (uint64_t*)fl; uint64_t* fle = flf + 1;
        volatile int* frb = (volatile int*)(fl + 16);
        float* fb = (float*)(fl + 32);
        float* ef = (float*)(fl + fl_bytes<TN>());   // TN x FSTR escape sums (extra smem, host-sized)
        auto dst = [&](int rb, float*& o, int& ld, int& rr) {
            if (rb * 128 < N0) { o = out0; ld = N0; rr = rb * 128; } else { o = out1; ld = N1; rr = (rb * 128 - N0) % N1; }
        };
        auto bulk = [&](float* o, int ld, int rr, const float* src) {   // lane t < T: column t's 128 rows, one op
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            if (lane < T) {
                asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 512;"
                             :: "l"(o + (size_t)lane * ld + rr), "r"(smem_u32(src + lane * FSTR)) : "memory");
                asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            }
            __syncwarp();
        };
        auto escapes = [&](int ua, int ub) {   // units [ua, ub): split at row-block boundaries
            for (int u = ua; u < ub;) {
                const int rb = u / KC, se = min(ub, (rb + 1) * KC);
                const int ea = esc_off[u], eb = esc_off[se];
                u = se;
                if (ea == eb) continue;
                for (int i = lane; i < TN * FSTR; i += 32) ef[i] = 0.f;
                __syncwarp();
                for (int e = ea + lane; e < eb; e += 32) {
                    const int4 r = esc[e];
                    const int rl = r.x - rb * 128, k = r.y;
                    const float dv = __int_as_float(r.z) - __int_as_float(r.w);
                    float xv[TN];
                    #pragma unroll
                    for (int t = 0; t < TN; t++) xv[t] = t < T ? __bfloat162float(x[(size_t)t * K + k]) : 0.f;   // all loads first
                    #pragma unroll
                    for (int t = 0; t < TN; t++) if (t < T) atomicAdd(&ef[t * FSTR + rl], dv * xv[t]);
                }
                __syncwarp();
                float* o; int ld, rr;
                dst(rb, o, ld, rr);
                bulk(o, ld, rr, ef);
            }
        };
        auto drains = [&](int nseg, int f0) {
            for (int f = 0; f < nseg; f++) {
                mbar_wait(smem_u32(flf), (f + f0) & 1);
                const int rb = *frb;
                float* o; int ld, rr;
                dst(rb, o, ld, rr);
                bulk(o, ld, rr, fb);
                if (lane == 0) mbar_arrive_cta(smem_u32(fle));
            }
        };
        escapes(UP + r0, UP + r1);
        if (n1 > 0) drains(n1, 0);
        if (rsig) {   // v271: router partial sums and escapes complete before the routing count
            if (lane < T) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(rsig, 1);
        }
        escapes(u0, u1);
        if (n2 > 0) drains(n2, n1);
        if (lane < T) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        return;
    }
""")
rp("""    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
    auto k = wgemmc_kernel<TN, S, MS>;""",
   """    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (((prew >> 23) & 1) ? TN * FSTR * 4 : 0);   // v366: PBR escape sums
    auto k = wgemmc_kernel<TN, S, MS>;""")
rp("""                   | ((_WCMS if T > 8 else 0) << 20), rfl[:1] if ert else st["nozi"])""",
   """                   | ((_WCMS if T > 8 else 0) << 20) | ((1 << 23) if (_PBR > 1 or (_PBR and T > 8)) else 0), rfl[:1] if ert else st["nozi"])""")
rp('_YTOK = int(os.environ.get("MUSE_YTOK", "1"))', '_PBR = int(os.environ.get("MUSE_PBR", "1"))   # v366: pooler wgemmc own-unit escapes + bulk reductions (1: T > 8, 2: all T)\n_YTOK = int(os.environ.get("MUSE_YTOK", "1"))')
open(out, "w").write(s)
print("wrote", out, len(s))
