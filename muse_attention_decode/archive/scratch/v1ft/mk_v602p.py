# PROBE (never submit): v600 + clock64 / globaltimer stamps in the attn8g3 V1F (15, 4) tail, written into gpart beyond the
# accumulators (float offset 16384 = u64 index 8192 + 16 * CTA). Read back by scratch/v1ft/stamps.py.
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
I0, I1 = "__global__ void __launch_bounds__(512, 1) attn8g3_kernel(", "__global__ void __launch_bounds__(512, 1) attn8y_kernel("
def rep1(a, b, region=True):
    global s
    if region:
        i0 = s.index(I0); i1 = s.index(I1)
        mid = s[i0:i1]; assert mid.count(a) == 1, (mid.count(a), a[:80]); s = s[:i0] + mid.replace(a, b) + s[i1:]; return
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
helpers = r'''
DEVI unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI unsigned long long ck64() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
'''
anchor = "// Arrival on a request's counter (acq_rel: publishes this CTA's partial, acquires the others').\n"
assert s.count(anchor) == 1
s = s.replace(anchor, helpers + anchor)
# stamp slot pointer (V1F 15x4 only)
rep1("  constexpr bool DR = V1F && CC == 1;   // direct reds (no cluster stage)",
     "  constexpr bool DR = V1F && CC == 1;   // direct reds (no cluster stage)\n"
     "  constexpr bool STP = V1F && CC == 0;\n"
     "  unsigned long long* stp = reinterpret_cast<unsigned long long*>(p.gpart + 16384) + 16 * (cid * C + rank);\n"
     "  if (STP && tid == 0) { stp[0] = gtimer(); stp[1] = ck64(); stp[14] = (unsigned long long)(rank | (kc << 8)); stp[12] = 0; stp[15] = 0; }")
# loop ends (thread 0 of each consumer warpgroup), before the 3-way merge
rep1("""    // ---- 4c. the three partials meet in the (free) ring: consumers 1, 2 store (O, l, m), consumer 0 merges and pushes
    named_bar(7, 384);   // every tile consumed: the ring is free
    float* stg = reinterpret_cast<float*>(ring);   // [2][38][128]""",
     """    // ---- 4c. the three partials meet in the (free) ring: consumers 1, 2 store (O, l, m), consumer 0 merges and pushes
    if (STP && wtid == 0) stp[2 + w] = ck64();
    named_bar(7, 384);   // every tile consumed: the ring is free
    float* stg = reinterpret_cast<float*>(ring);   // [2][38][128]""")
rep1("""    named_bar(7, 384);
    if (w == 0) {
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mk[3], wk[3];
        mk[0] = m[hf];""", """    named_bar(7, 384);
    if (STP && tid == 0) stp[5] = ck64();
    if (w == 0) {
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mk[3], wk[3];
        mk[0] = m[hf];""")
rep1("""      } else {
      // push: row (token 2*cwp + hf, head g) -> CTA row % C (thread pairs trade halves: 16-byte stores)
      cluster_wait();""", """      } else {
      // push: row (token 2*cwp + hf, head g) -> CTA row % C (thread pairs trade halves: 16-byte stores)
      if (STP && tid == 0) stp[6] = ck64();
      cluster_wait();""")
rep1("""        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
      }
    }
    }
  }""", """        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
      if (STP && tid == 0) stp[7] = ck64();
      }
    }
    }
  }""")
rep1("""  if constexpr (!DR) {
  mbar_wait(rxbar, 0);
  if (C > 4) {""", """  if constexpr (!DR) {
  mbar_wait(rxbar, 0);
  if (STP && tid == 0) stp[8] = ck64();
  if (C > 4) {""")
rep1("""  }   // !DR
  if constexpr (DR) {   // four row-group tickets""", """  }   // !DR
  if (STP && tid == 0) stp[9] = ck64();
  if constexpr (DR) {   // four row-group tickets""")
rep1("""  if (Kp == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);
  __syncthreads();
  if (s_flag[0] == 0) return;""", """  if (Kp == 1) return;
  __syncthreads();
  if (STP && tid == 0) stp[10] = ck64();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);
  if (STP && tid == 0) { stp[11] = ck64(); stp[13] = gtimer(); stp[15] = s_flag[0]; }
  __syncthreads();
  if (s_flag[0] == 0) return;""")
# finalize end: after the finalize block (end of kernel)
rep1("""      const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
      finalize_row8s(p, lt, o, vs, gv, tok0 + (row >> 3), hkv * 8 + (row & 7), d8, act);
    }
  }
}""", """      const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
      finalize_row8s(p, lt, o, vs, gv, tok0 + (row >> 3), hkv * 8 + (row & 7), d8, act);
    }
  }
  if (STP && tid == 0) stp[12] = ck64();
}""")
s = s.replace('load_inline("muse_attn_v600"', 'load_inline("muse_attn_v602p"')
open(dst, "w").write(s)
print("wrote", dst)
