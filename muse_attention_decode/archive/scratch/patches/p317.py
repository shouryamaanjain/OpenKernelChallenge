# v317 = base + attn8q last-arriver fast path: thread 0 reads the request's counter (acquire) while the cluster's
# partials arrive; if the other K - 1 clusters' rank-r CTAs already arrived (count == K - 1, so their sums are complete
# and visible), this CTA adds its rows to those sums straight from L2 and finalizes them: no red.add, no acq_rel atomic
# (H200 probe19: merge + red.add + arrive_last ~2 us of the verify16/32 full tail). Otherwise the usual path.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("template <int CREG>   // consumer registers after setmaxnreg")
z = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA", a)
k = s[a:z]
old = """  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTQ / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const Part4 a = merge_rows_h2(RX + (act ? ri : 0) * 32, RX + 2 * C * nmine_max * 32 + (act ? ri : 0) * 2, nmine_max, 2 * C, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    if (p.K == 1) {
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
    } else if (act) {   // add (sum w O, sum w l) 2^M to the request's accumulators
      float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
      const float sc = (a.m == -INFINITY) ? 0.f : ex2(a.m);
      red_add_v4(ga + 4 * d4, a.o.x * sc, a.o.y * sc, a.o.z * sc, a.o.w * sc);
      if (d4 == 0) red_add_f32(ga + 64, a.l * sc);
    }
  }
  if (p.K == 1) return;
  __syncthreads();"""
new = """  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
  int* const ctr = p.counter + (b * p.ngrp + grp) * C + rank;
  int cnt0 = 0;
  if (p.K > 1 && tid == 0) asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(cnt0) : "l"(ctr) : "memory");
  mbar_wait(rxbar, 0);
  if (p.K > 1) {
    if (tid == 0) s_flag[1] = (cnt0 == p.K - 1);   // every other cluster's sums are in gpart (acquired)
    __syncthreads();
  }
  const bool fastp = p.K > 1 && s_flag[1];
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTQ / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    Part4 a = merge_rows_h2(RX + (act ? ri : 0) * 32, RX + 2 * C * nmine_max * 32 + (act ? ri : 0) * 2, nmine_max, 2 * C, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    if (p.K == 1) {
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
    } else if (fastp) {   // the request's last cluster: the others' sums + this cluster's rows, re-zeroed for the next call
      float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
      const float sc = (a.m == -INFINITY) ? 0.f : ex2(a.m);
      Part4 t4 = {0.f, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
      if (act) {
        const float4 g4 = __ldcg(reinterpret_cast<const float4*>(ga) + d4);
        const float gl = __ldcg(ga + 64);
        t4.o = make_float4(fmaf(a.o.x, sc, g4.x), fmaf(a.o.y, sc, g4.y), fmaf(a.o.z, sc, g4.z), fmaf(a.o.w, sc, g4.w));
        t4.l = fmaf(a.l, sc, gl);
        reinterpret_cast<float4*>(ga)[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (d4 == 0) ga[64] = 0.f;
      }
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, t4, vs, gv, tok0 + j, qh, d4, act);
    } else if (act) {   // add (sum w O, sum w l) 2^M to the request's accumulators
      float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
      const float sc = (a.m == -INFINITY) ? 0.f : ex2(a.m);
      red_add_v4(ga + 4 * d4, a.o.x * sc, a.o.y * sc, a.o.z * sc, a.o.w * sc);
      if (d4 == 0) red_add_f32(ga + 64, a.l * sc);
    }
  }
  if (p.K == 1) return;
  if (fastp) {
    if (tid == 0) *ctr = 0;   // never incremented by this CTA: K - 1 -> 0 for the next call
    return;
  }
  __syncthreads();"""
assert k.count(old) == 1, k.count(old)
k = k.replace(old, new)
s = s[:a] + k + s[z:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
