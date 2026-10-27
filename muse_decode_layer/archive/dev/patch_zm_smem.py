"""z-mode unpooler (T = 1 combine fold) with its z slices and post-norm gains staged in shared memory (cp.async)
instead of registers: the register-held version (pwv[4][16] + zv[4][4] float4) made wgemm_kernel<8, 6, true> 152
registers x 320 threads, so the early-launched bnd4z (150 x 256) could not co-reside: H100 d1 timeline, bnd4z started
only 1.1 us before the unpooler's end (bnd4 #1 starts 3.3 us before the o-proj's end) and ran +3.5 us vs +2.0.
Before the PDL wait each lane cp.asyncs its gain slices (weights) into smem and warms its z lines; after it, one
round of cp.async for every unit's z slice, wait_all, then per unit: smem reads -> scale -> bf16 -> swizzled B tile.
python patch_zm_smem.py layer.py out.py tag"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


i = s.index("        if constexpr (zm) {   // all lanes: build the B tiles from the routes' fp32 rows once moe8 has completed")
j = s.index("            return;\n        }\n", i)
new_builder = r'''        if constexpr (zm) {   // all lanes: build the B tiles from the routes' fp32 rows once moe8 has completed (T = 1: 8 columns)
            constexpr int MU = 4;   // units per CTA (host-checked: 512 units over 132 CTAs)
            const int c = lane >> 2, q = lane & 3;
            // staging after the flush buffer: z [MU][8 cols][64] fp32, post-norm gains [MU][64] fp32 (cp.async: no registers held)
            float* zst = reinterpret_cast<float*>(fl + fl_bytes<TN>());
            float* pwst = zst + MU * 8 * 64;
            // before the wait (weights / inputs): the gain slices, one expert scale per lane, and the z lines warmed in L2
            if (c == 0) {
                #pragma unroll
                for (int i = 0; i < MU; i++) {
                    const int kc = (u0 + (i < nu ? i : 0)) % KC;
                    #pragma unroll
                    for (int jj = 0; jj < 4; jj++)
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(pwst + i * 64 + q * 16 + 4 * jj)),
                                     "l"(zpw + kc * 64 + q * 16 + 4 * jj) : "memory");
                }
            }
            const float gsl = __ldg(zgs2 + lane);   // lane e holds expert e's W2 global scale
            const int ls = *zls;
            // warm this lane's z slices in L2 while moe8 runs (one real load per 32-byte sector; values discarded: the
            // rows of non-local slots are never written and would otherwise be DRAM misses after the judge's flush;
            // the local rows' lines then hold moe8's red.adds; everything is re-read with .cg after the wait)
            #pragma unroll
            for (int i = 0; i < MU; i++) {
                const int kc = (u0 + (i < nu ? i : 0)) % KC;
                const float* zp1 = zr + (size_t)c * 4096 + kc * 64 + q * 16;
                unsigned dmy0, dmy1;
                asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(dmy0) : "l"(zp1) : "memory");
                asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(dmy1) : "l"(zp1 + 8) : "memory");
            }
            PDL_WAIT();
            if (lane == 0) PDL_TRIGGER();
            // one round trip: the route's id and every unit's z slice (z rows of non-local slots are zero)
            const int idc = c < T ? __ldcg(zids + c) : -1;
            #pragma unroll
            for (int i = 0; i < MU; i++) {
                const int kc = (u0 + (i < nu ? i : 0)) % KC;
                #pragma unroll
                for (int jj = 0; jj < 4; jj++)
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(zst + (i * 8 + c) * 64 + q * 16 + 4 * jj)),
                                 "l"(zr + (size_t)c * 4096 + kc * 64 + q * 16 + 4 * jj) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_all;" ::: "memory");
            __syncwarp();   // the c == 0 lanes' gain slices are read by every lane
            const int e = idc - ls;
            const bool loc = c < T && e >= 0 && e < 32;
            const float gg = __shfl_sync(0xffffffffu, gsl, loc ? e : 0);
            const float g = loc ? gg : 0.f;
            #pragma unroll 1
            for (int i = 0; i < MU; i++) {
                if (i >= nu) break;
                const int u = u0 + i, rb = u / KC;
                unsigned char* bt = smem + i * STG + ABYTES;
                const float4* zs4 = reinterpret_cast<const float4*>(zst + (i * 8 + c) * 64 + q * 16);
                const float4* ws4 = reinterpret_cast<const float4*>(pwst + i * 64 + q * 16);
                float v[16];
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const float4 a = zs4[jj], w = ws4[jj];
                    v[4 * jj] = a.x * g * w.x; v[4 * jj + 1] = a.y * g * w.y; v[4 * jj + 2] = a.z * g * w.z; v[4 * jj + 3] = a.w * g * w.w;
                }
                if (rb == 0) {   // each k chunk once: the route's sum of squares (fp32, before rounding)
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
                // the x TMA's 128B swizzle: 16-byte chunk j of row c at chunk j ^ (c & 7)
                *reinterpret_cast<uint4*>(bt + c * 128 + (((2 * q) ^ (c & 7)) << 4)) = make_uint4(h[0], h[1], h[2], h[3]);
                *reinterpret_cast<uint4*>(bt + c * 128 + (((2 * q + 1) ^ (c & 7)) << 4)) = make_uint4(h[4], h[5], h[6], h[7]);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) mbar_arrive_cta(smem_u32(&full[i]));
            }
'''
s = s[:i] + new_builder + s[j:]
# z-mode launches need the staging bytes (z [4][8][64] + gains [4][64] fp32 = 9 KB)
k = s.index("static void wgemm_launch(")
old_sm = "    size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;\n"
kk = s.index(old_sm, k)
s = s[:kk] + "    size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (ZM ? (4 * 8 * 64 + 4 * 64) * 4 : 0);\n" + s[kk + len(old_sm):]
s = re.sub(r'"muse_layer_v\d+[a-z]*(_\w+)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"' if m.group(1) != "_pj" else m.group(0), s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
