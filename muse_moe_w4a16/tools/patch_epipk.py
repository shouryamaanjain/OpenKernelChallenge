"""EPIPK: the external WGS kernel's phase-A epilogue stores h as bf16 PAIRS.

wgs_epi_tile<phase A> wrote each SwiGLU value with its own 2-byte st.global (2 per lane per n-tile): a warp's store
instruction covered rows 2t (h = 0) or 2t + 1 (h = 1) of the n-tile's [8 token rows][8 k] block, i.e. 16-B halves of
four 32-B sectors (partial-sector writes, two store instructions per 128 B). Lane (g, t) holds h(col g, tokens 2t,
2t + 1); one shfl.xor 4 hands lane g^1 the value it needs, then even-g lanes store (token 2t, cols g, g + 1) and odd-g
lanes (token 2t + 1, cols g - 1, g) as one 4-byte bf16x2 each: one instruction writes the whole 128-B block (four full
sectors). Same values, same addresses, same per-token predication (tk < cnt). -DOKC_EPIPK=1 (default 0: as before).
Hybrid file, _X_CUDA_SRC only.
usage: python tools/patch_epipk.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif",
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_EPIPK\n#define OKC_EPIPK 0  // tools/patch_epipk.py\n#endif\n"
    "#ifndef OKC_EPITANH\n#define OKC_EPITANH 0  // tools/patch_epipk.py: phase-A silu with one tanh.approx (EPIPK path)\n#endif\n"
    "#ifndef OKC_EPIRCP\n#define OKC_EPIRCP 0  // tools/patch_epipk.py: phase-A silu 1 / (1 + e) by Newton steps, not MUFU.RCP\n#endif")
rep("""    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }""", """    const float gsc = p.gsA[e] * TWO62;
#if OKC_EPIPK
    // EPIPK: bf16 pairs (lane g^1 swaps one value), one 4-byte store per lane: the warp writes the n-tile's whole
    // [8 token rows][8 k] block of 128 B in one instruction
    {
      float v[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
#if OKC_EPITANH
        // silu(x) = x / 2 * (1 + tanh(x / 2)): one MUFU (tanh.approx, rel. error ~2^-11, far below bf16's 2^-8)
        // instead of ex2 + rcp on the quarter-rate XU pipe
        const float hg = 0.5f * gt;
        float th;
        asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(hg));
        v[h] = probe_q(fmaf(hg, th, hg) * up);
#elif OKC_EPIRCP
        // 1 / (1 + e) without MUFU.RCP: integer seed + 3 Newton steps on the FMA pipe (e clamped: d in [1, 2^100])
        const float dd = 1.f + fminf(__expf(-gt), 1.2676506e30f);
        float r = __int_as_float(0x7EF311C3 - __float_as_int(dd));
        r = r * fmaf(-dd, r, 2.f);
        r = r * fmaf(-dd, r, 2.f);
        r = r * fmaf(-dd, r, 2.f);
        v[h] = probe_q(gt * r * up);
#else
        v[h] = probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up);
#endif
      }
      const bool odd = (g & 1) != 0;
      const float o = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);  // even lanes get g+1's token 2t, odd g-1's 2t+1
      const int tk = nt * 8 + 2 * t + (odd ? 1 : 0);
      if (tk < cnt) {
        const int c0 = col & ~1;  // the pair's first column (even)
        __nv_bfloat162 pr = odd ? __floats2bfloat162_rn(o, v[1]) : __floats2bfloat162_rn(v[0], o);
        uint32_t* dst = reinterpret_cast<uint32_t*>(p.xB + (size_t)S.jrow[j] * HD +
            (size_t)((((c0 >> 8) * ntt + (tk >> 3)) * 32 + ((c0 & 255) >> 3)) * 64 + (tk & 7) * 8 + (c0 & 7)));
        asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\\n" ::"l"(dst), "r"(*reinterpret_cast<uint32_t*>(&pr)),
                     "l"(0x14F0000000000000ull) : "memory");
      }
    }
#else
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
#endif""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
