# p427: attn8q direct reduction (DR): each consumer warpgroup red.adds its unnormalized rows x 2^m (the fixed reference
# of the K > 1 path) straight into the request's accumulators; one counter per request (K*C CTAs); the last CTA
# finalizes all 128 rows (gates read from global). Skips the cluster push, the owner merge and the second-level merge.
# usage: p427.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:120])
    s = s.replace(a, b)
rep("template <int CREG, int CC = 0>   // consumer registers after setmaxnreg (gatherers drop to 40); CC: compile-time cluster size\n__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {",
    "template <int CREG, int CC = 0, int DR = 0>   // consumer registers after setmaxnreg (gatherers drop to 40); CC: compile-time cluster size; DR: direct reduction\n__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
# accumulators / counter warm-up also for DR with K == 1
rep("  if (p.K > 1 && tid == 32 && q == 0) {   // the group's accumulators and counters into L2\n",
    "  if ((DR ? nparts > 1 : p.K > 1) && tid == 32 && q == 0) {   // the group's accumulators and counters into L2\n")
# consumer push -> direct reds
old_push_head = """    // ---- 4c. push partial rows: row (token 2*cwp + hf, head 8*h + g); 2 partials per row per CTA (one per parity).
    // Thread t holds dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2).
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
"""
new_push_head = """    // ---- 4c. push partial rows: row (token 2*cwp + hf, head 8*h + g); 2 partials per row per CTA (one per parity).
    // Thread t holds dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2).
    cluster_wait();
    if (DR) {   // unnormalized rows x 2^m (m = R / 8) straight into the request's accumulators
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float lt = o[32 + 2 * hf];
        const float sc = lt > 0.f ? ex2(R[hf] * 0.125f) : 0.f;
        const int row = (2 * cwp + hf) * 16 + h * 8 + g;
        float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
        #pragma unroll
        for (int mm = 0; mm < 4; mm++)
          red_add_v4(ga + 16 * mm + 4 * t, o[8 * mm + 2 * hf] * sc, o[8 * mm + 4 + 2 * hf] * sc, o[8 * mm + 1 + 2 * hf] * sc, o[8 * mm + 5 + 2 * hf] * sc);
        if (t == 0) red_add_f32(ga + 64, lt * sc);
      }
    } else {
    const uint32_t rx_base = smem_u32(RX);
"""
rep(old_push_head, new_push_head)
old_push_tail = """      if (t == 0) st_async_v2(dml, R[hf] * 0.125f, lt, bar);
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\\n" ::: "memory");
  }
  if (is_gather) cluster_wait();

  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
"""
new_push_tail = """      if (t == 0) st_async_v2(dml, R[hf] * 0.125f, lt, bar);
    }
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\\n" ::: "memory");
  }
  if (is_gather) cluster_wait();

  if (DR) {   // the request's last CTA finalizes all rows (8 lanes per row); accumulators re-zeroed for the next call
    __syncthreads();
    if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C, nparts);
    __syncthreads();
    if (s_flag[0] == 0) return;
    #pragma unroll 1
    for (int r0 = 0; r0 < ROWS; r0 += NTQ / 8) {
      const int row = r0 + (tid >> 3), d8 = tid & 7;
      const bool act = row < ROWS;
      const int j = (act ? row : 0) >> 4, qh = grp * 16 + ((act ? row : 0) & 15);
      float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + (act ? row : 0)) * PSTR;
      float o[8], lt = 0.f;
      uint4 gv = make_uint4(0, 0, 0, 0);
      if (act) {
        gv = __ldg(reinterpret_cast<const uint4*>(p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + d8 * 8));
        const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
        lt = __ldcg(ga + 64);
        o[0] = a0.x; o[1] = a0.y; o[2] = a0.z; o[3] = a0.w; o[4] = a1.x; o[5] = a1.y; o[6] = a1.z; o[7] = a1.w;
        reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
        reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (d8 == 0) ga[64] = 0.f;
      } else {
        #pragma unroll
        for (int e = 0; e < 8; e++) o[e] = 0.f;
      }
      finalize_row8(p, lt, o, vs, gv, tok0 + j, qh, d8, act);
    }
    return;
  }

  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
"""
rep(old_push_tail, new_push_tail)
# host: DR instance on pt_prefetch bit 41
rep("      auto kq = (pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>;   // (a compile-time C = 2 instance runs slower)\n",
    "      auto kq = ((pt_prefetch >> 41) & 1) ? ((pt_prefetch & 131072) ? attn8q_kernel<112, 0, 1> : attn8q_kernel<104, 0, 1>)\n"
    "                                          : ((pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>);   // (a compile-time C = 2 instance runs slower)\n")
# python flag + gpart sizing
rep("Q_CREG = 104             # attn8q consumer registers (104 or 112)\n",
    "Q_CREG = 104             # attn8q consumer registers (104 or 112)\nQ_DRED = True            # attn8q: consumers red.add their rows straight into the request's accumulators (no cluster merge)\n")
rep("        gpart = torch.zeros(max(1, batch * ngrp * K * length * 16 * 68 if K > 1 else 1), dtype=torch.float32, device=dev)\n",
    "        gpart = torch.zeros(max(1, batch * ngrp * K * length * 16 * 68 if K > 1 else 1, batch * ngrp * 128 * 68 if (length == 8 and Q_DRED) else 1), dtype=torch.float32, device=dev)\n")
rep("                  | ((65536 | (131072 if Q_CREG == 112 else 0) if ATTN8Q else 32768) if (length == 8 and not cfg[\"window\"] and batch in SPLITPROD_BATCHES) else 0)\n",
    "                  | ((65536 | (131072 if Q_CREG == 112 else 0) | ((1 << 41) if Q_DRED else 0) if ATTN8Q else 32768) if (length == 8 and not cfg[\"window\"] and batch in SPLITPROD_BATCHES) else 0)\n")
open(dst, "w").write(s)
print("wrote", dst)
