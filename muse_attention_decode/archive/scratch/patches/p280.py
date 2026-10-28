# v280 = v276 + attn8q DRED instance: single-CTA clusters (C = 1, K > 1) add each consumer warpgroup's partial rows,
# scaled to the absolute reference 2^(R/8), straight into the request's global accumulators (no DSMEM push, no RX
# buffer, no in-CTA merge); verify16/32 full split (8,1) / (4,1).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:80])
    s = s.replace(old, new)
rep("template <int CREG>   // consumer registers after setmaxnreg (gatherers drop to 40)\n__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {",
    "template <int CREG, bool DRED = false>   // consumer registers after setmaxnreg (gatherers drop to 40); DRED: C = 1, K > 1,\n"
    "// every consumer warpgroup red.adds its partial rows into the request's accumulators (no push / CTA merge)\n"
    "__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
old_push = """    // ---- 4c. push partial rows: row (token 2*cwp + hf, head 8*h + g); 2 partials per row per CTA (one per parity).
    // Thread t holds dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2).
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);"""
new_push = """    // ---- 4c. push partial rows: row (token 2*cwp + hf, head 8*h + g); 2 partials per row per CTA (one per parity).
    // Thread t holds dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2).
    if (DRED) {   // (sum P' v, sum P') 2^(R/8) = (sum 2^(S cs + 8) v, ...): the absolute reference of the global merge
      float* gb = p.gpart + (size_t)(b * p.ngrp + grp) * ROWS * PSTR;
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float sc = ex2(R[hf] * 0.125f);
        float* ga = gb + ((2 * cwp + hf) * 16 + h * 8 + g) * PSTR;
        #pragma unroll
        for (int mm = 0; mm < 4; mm++)
          red_add_v4(ga + 16 * mm + 4 * t, o[8 * mm + 2 * hf] * sc, o[8 * mm + 4 + 2 * hf] * sc, o[8 * mm + 1 + 2 * hf] * sc,
                     o[8 * mm + 5 + 2 * hf] * sc);
        if (t == 0) red_add_f32(ga + 64, o[32 + 2 * hf] * sc);
      }
    } else {
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);"""
rep(old_push, new_push)
old_tail = """      if (t == 0) st_async_v2(dst + 32 * 4, R[hf] * 0.125f, lt, bar);
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\\n" ::: "memory");
  }
  if (is_gather) cluster_wait();

  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTQ / 16) {"""
new_tail = """      if (t == 0) st_async_v2(dst + 32 * 4, R[hf] * 0.125f, lt, bar);
    }
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\\n" ::: "memory");
  }
  if (is_gather) cluster_wait();

  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
  if (!DRED) {
  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTQ / 16) {"""
rep(old_tail, new_tail)
old_end = """      red_add_v4(ga + 4 * d4, a.o.x * sc, a.o.y * sc, a.o.z * sc, a.o.w * sc);
      if (d4 == 0) red_add_f32(ga + 64, a.l * sc);
    }
  }
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);"""
new_end = """      red_add_v4(ga + 4 * d4, a.o.x * sc, a.o.y * sc, a.o.z * sc, a.o.w * sc);
      if (d4 == 0) red_add_f32(ga + 64, a.l * sc);
    }
  }
  }
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);"""
rep(old_end, new_end)
# host: DRED instance for C == 1, K > 1 (no RX buffer)
old_h = """      const size_t smemq = QS * QSLOT + 4 * VT_BYTES + 2 * QS * TILE * 4 + QPL * 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * QS + 2) * 8 + 64 + 128
                           + nmine * 128 + 32 * 128 + (size_t)2 * C * nmine * PSTR_H * 4;"""
new_h = """      const bool dred = C == 1 && K > 1;
      const size_t smemq = QS * QSLOT + 4 * VT_BYTES + 2 * QS * TILE * 4 + QPL * 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * QS + 2) * 8 + 64 + 128
                           + nmine * 128 + 32 * 128 + (dred ? (size_t)0 : (size_t)2 * C * nmine * PSTR_H * 4);"""
rep(old_h, new_h)
old_k = """      auto kq = (pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>;"""
new_k = """      auto kq = dred ? ((pt_prefetch & 131072) ? attn8q_kernel<112, true> : attn8q_kernel<104, true>)
                     : ((pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>);"""
rep(old_k, new_k)
rep("F8_K16 = None; F8_C16 = None; F8_K32 = None; F8_C32 = None", "F8_K16 = 8; F8_C16 = 1; F8_K32 = 4; F8_C32 = 1")
s = re.sub(r'muse_attn_v\d+[a-z]*"', 'muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
