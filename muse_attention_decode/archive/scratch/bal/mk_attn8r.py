# attn8r = attn8q with a direct epilogue: each consumer warpgroup red.adds its partial (fixed-reference weights 2^m)
# into the request's global accumulators and arrives on the request's counter; the last warpgroup to arrive
# finalizes the request (one thread per row). No DSMEM push, no cluster merge, no gatherer re-grow.
src = open("scratch/bal/attn8q_orig.cu").read()


def rep(a, b, cnt=1):
    global src
    n = src.count(a)
    assert n == cnt, (n, a[:100])
    src = src.replace(a, b)


rep("""template <int CREG>   // consumer registers after setmaxnreg (gatherers drop to 40)
__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {""",
"""// attn8r: attn8q with a direct epilogue (each consumer warpgroup adds its partial to the request's accumulators,
// the request's last warpgroup finalizes it; the gatherer leaves after its loop)
template <int CREG>   // consumer registers after setmaxnreg (gatherers drop to 40)
__global__ void __maxnreg__(96) attn8r_kernel(Params p, int chunk) {""")

# gatherer: done after its loop (no re-grow, no merge)
rep("""    cp_wait<0>();
    named_bar(14, NTQ);   // re-grow only after every consumer grew its registers (else a deadlock)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n" ::: "memory");
  } else {""",
"""    cp_wait<0>();
    named_bar(14, NTQ);   // the consumers grew their registers (else a deadlock)
    return;
  } else {""")

# consumers: direct epilogue replaces the push and everything after
a = src.index("    // ---- 4c. push partial rows")
src = src[:a] + """    // ---- 4c. this warpgroup's partial rows -> the request's accumulators (sum 2^m O, sum 2^m l); thread t holds dims
    // 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2)
    float* gacc = p.gpart + (size_t)(b * p.ngrp + grp) * ROWS * PSTR;
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const float lt = o[32 + 2 * hf];
      if (lt > 0.f) {
        const float sc = ex2(R[hf] * 0.125f);
        float* ga = gacc + ((2 * cwp + hf) * 16 + h * 8 + g) * PSTR;
        #pragma unroll
        for (int mm = 0; mm < 4; mm++)
          red_add_v4(ga + 16 * mm + 4 * t, o[8 * mm + 2 * hf] * sc, o[8 * mm + 4 + 2 * hf] * sc, o[8 * mm + 1 + 2 * hf] * sc, o[8 * mm + 5 + 2 * hf] * sc);
        if (t == 0) red_add_f32(ga + 64, lt * sc);
      }
    }
    __shared__ int wflag[4];
    named_bar(8 + w, 128);
    if ((tid & 127) == 0) wflag[w] = arrive_last(p.counter + (b * p.ngrp + grp) * C, 4 * nparts);
    named_bar(8 + w, 128);
    if (wflag[w] == 0) return;
    // ---- 5. the request's last warpgroup: one thread per row (token row >> 4, head row & 15); re-zeroed for the next call
    {
      const int row = tid & 127, j = row >> 4, qh = grp * 16 + (row & 15);
      float* ga = gacc + row * PSTR;
      float4 a[16];
      #pragma unroll
      for (int k = 0; k < 16; k++) a[k] = __ldcg(reinterpret_cast<const float4*>(ga) + k);
      const float lt = __ldcg(ga + 64);
      const uint4* gp = reinterpret_cast<const uint4*>(p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64);
      uint4 gv[8];
      #pragma unroll
      for (int k = 0; k < 8; k++) gv[k] = __ldg(gp + k);
      #pragma unroll
      for (int k = 0; k < 16; k++) reinterpret_cast<float4*>(ga)[k] = make_float4(0.f, 0.f, 0.f, 0.f);
      ga[64] = 0.f;
      const float inv = lt > 0.f ? vs * rcp_approx(lt) : 0.f;
      float ss = 0.f;
      #pragma unroll
      for (int k = 0; k < 16; k++) {
        a[k].x *= inv; a[k].y *= inv; a[k].z *= inv; a[k].w *= inv;
        ss = fmaf(a[k].x, a[k].x, fmaf(a[k].y, a[k].y, fmaf(a[k].z, a[k].z, fmaf(a[k].w, a[k].w, ss))));
      }
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      uint4* op = reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64);
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv[k]);
        const float x[8] = {a[2 * k].x, a[2 * k].y, a[2 * k].z, a[2 * k].w, a[2 * k + 1].x, a[2 * k + 1].y, a[2 * k + 1].z, a[2 * k + 1].w};
        uint32_t ov[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          const float2 gg = __bfloat1622float2(gh[i]);
          const float s0 = rcp_approx(1.f + ex2(-1.4426950408889634f * gg.x)), s1 = rcp_approx(1.f + ex2(-1.4426950408889634f * gg.y));
          __nv_bfloat162 v2 = __floats2bfloat162_rn(x[2 * i] * r * s0, x[2 * i + 1] * r * s1);
          ov[i] = *reinterpret_cast<uint32_t*>(&v2);
        }
        op[k] = make_uint4(ov[0], ov[1], ov[2], ov[3]);
      }
    }
  }
}
"""
open("scratch/bal/attn8r.cu", "w").write(src)
print("ok", len(src))
