# p332 (on v331b): COOP slots in LL format: every 8-byte word = {data, epoch} (single-copy atomic), so the finalizers
# poll the data itself: no release fence, no ticket barrier. epoch = call index + 1 from one ticket taken in the prologue
# (every call adds 132 tickets; never reset). Slot row: 33 words (32 f16x2 of o / l in the push order, w) x 8 B, 272 B.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, anchor=None):
    global s
    st = s.index(anchor) if anchor else 0
    i = s.index(old, st)
    s = s[:i] + new + s[i + len(old):]
G3 = "attn8g3_kernel(Params p, int chunk) {"
# prologue ticket (tid 0; its result is first needed after the consumer loop)
rep("""  cluster_arrive();
  if (tid < 384) {   // the consumers load the prologue rows""", """  cluster_arrive();
  int tkt = 0;
  if (COOP && tid == 0) asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], 1;\\n" : "=r"(tkt) : "l"(p.counter) : "memory");
  if (tid < 384) {   // the consumers load the prologue rows""", G3)
rep("""    named_bar(7, 384);   // every tile consumed: the ring is free
    float* stg = reinterpret_cast<float*>(ring);   // [2][38][128]""", """    if (COOP && tid == 0) s_flag[1] = tkt / (2 * KCO) + 1;   // this call's epoch
    named_bar(7, 384);   // every tile consumed: the ring is free
    float* stg = reinterpret_cast<float*>(ring);   // [2][38][128]""", G3)
old_slot = rep_src = None
i0 = s.index("      if constexpr (COOP) {   // the merged rows -> this split's global slot", s.index(G3))
i1 = s.index("      } else {\n      // push: row (token 2*cwp + hf, head g) -> CTA row % C", i0)
new_slot = r'''      if constexpr (COOP) {   // the merged rows -> this split's global slot, LL words {data, epoch} (8-byte atomic)
        const uint32_t ep = (uint32_t)s_flag[1];
        uint8_t* slot = reinterpret_cast<uint8_t*>(p.gpart) + (size_t)(hkv * KCO + kc) * 64 * 272;
        #pragma unroll
        for (int hf = 0; hf < 2; hf++) {
          const float lt = o[32 + 2 * hf];
          const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
          uint32_t x[4][2];
          #pragma unroll
          for (int mm = 0; mm < 4; mm++) {
            x[mm][0] = h2u(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
            x[mm][1] = h2u(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
          }
          const bool odd = t & 1;
          const int row = (2 * cwp + hf) * 8 + g;
          uint8_t* rp = slot + row * 272;
          #pragma unroll
          for (int k = 0; k < 2; k++) {
            const uint32_t g0 = odd ? x[2 * k][0] : x[2 * k + 1][0], g1 = odd ? x[2 * k][1] : x[2 * k + 1][1];
            const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
            const uint32_t k0 = odd ? x[2 * k + 1][0] : x[2 * k][0], k1 = odd ? x[2 * k + 1][1] : x[2 * k][1];
            const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
            const int wi = 8 * (2 * k + (odd ? 1 : 0)) + 4 * (t >> 1);   // first of the vector's 4 data words
            asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "l"(rp + wi * 8), "r"(v.x), "r"(ep), "r"(v.y), "r"(ep) : "memory");
            asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "l"(rp + wi * 8 + 16), "r"(v.z), "r"(ep), "r"(v.w), "r"(ep) : "memory");
          }
          if (t == 0) asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1, %2};\n" :: "l"(rp + 32 * 8), "r"(__float_as_uint(lt * ex2(m[hf] - OFFSET))), "r"(ep) : "memory");
        }
'''
s = s[:i0] + new_slot + s[i1:]
# finalize: no ticket barrier; poll the LL words
i0 = s.index("  if constexpr (COOP) {\n    __syncthreads();   // consumer 0's slot stores precede the arrival", s.index(G3))
i1 = s.index("      float* red = reinterpret_cast<float*>(ring);   // [16 warps][8 chunks][9]", i0)
new_fin = r'''  if constexpr (COOP) {
    __syncthreads();   // the epoch (s_flag[1]) is visible to every thread; the ring is free
    if (kc < 64) {   // row kc of this head from the 66 slots: thread (split group sg: splits sg, sg + 64; chunk c8)
      const int c8 = tid & 7, sg = tid >> 3;
      const uint32_t ep = (uint32_t)s_flag[1];
      const uint8_t* base = reinterpret_cast<const uint8_t*>(p.gpart) + (size_t)hkv * KCO * 64 * 272 + (size_t)kc * 272;
      float acc[8], W = 0.f;
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = 0.f;
      #pragma unroll
      for (int u = 0; u < 2; u++) {
        const int sp = sg + 64 * u;
        if (sp < KCO) {
          const uint8_t* rp = base + (size_t)sp * 64 * 272;
          uint4 a, bq;
          uint2 wv;
          for (;;) {   // LL: every word carries this call's epoch once its writer stored it
            asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(rp + 32 * c8) : "memory");
            asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(bq.x), "=r"(bq.y), "=r"(bq.z), "=r"(bq.w) : "l"(rp + 32 * c8 + 16) : "memory");
            asm volatile("ld.relaxed.gpu.global.v2.u32 {%0, %1}, [%2];\n" : "=r"(wv.x), "=r"(wv.y) : "l"(rp + 32 * 8) : "memory");
            if (a.y == ep && a.w == ep && bq.y == ep && bq.w == ep && wv.y == ep) break;
          }
          const float w = __uint_as_float(wv.x);
          W += w;
          const uint32_t xw[4] = {a.x, a.z, bq.x, bq.z};
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&xw[e]));
            acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
            acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
          }
        }
      }
      #pragma unroll
      for (int sh = 8; sh <= 16; sh <<= 1) {
        W += __shfl_xor_sync(0xffffffffu, W, sh);
        #pragma unroll
        for (int e = 0; e < 8; e++) acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], sh);
      }
'''
s = s[:i0] + new_fin + s[i1:]
# the slot buffer is 2 x 66 x 64 x 272 B = 2.3 MB: make gpart big enough for COOP
rep("""        gpart = torch.zeros(max(1, batch * ngrp * K * length * 16 * 68 if K > 1 else 1), dtype=torch.float32, device=dev)""",
    """        gpart = torch.zeros(max(1, batch * ngrp * K * length * 16 * 68 if K > 1 else 1, 2 * 66 * 64 * 68 if (K == 66 and C == 1) else 1), dtype=torch.float32, device=dev)""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v332"', s)
open(dst, "w").write(s)
print("ok")
