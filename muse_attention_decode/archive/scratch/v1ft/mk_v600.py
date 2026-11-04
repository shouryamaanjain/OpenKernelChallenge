# v600 = v585 + attn8g3 V1F template param V1K (the V1F path's clusters per KV head, was 15) + new V1F instances selected by
# the host knob V1F_SPLIT = (K, C):  (30, 2) / (33, 2): the existing cluster-of-2 merge path;  (60, 1) / (66, 1): DR = direct
# reds: after the in-CTA 3-way merge, consumer warpgroup 0 red.adds its 64 rows (fixed-reference absolute scale, 16-byte reds)
# straight into the head's accumulators -- no DSMEM push / rx / cluster merge, no cluster barriers -- then the existing ticket
# (one counter per KV head, V1K arrivals) and the last arriver finalizes all 64 rows.  V1F_SPLIT = None keeps the (15, 4)
# instance byte-identical (default instance has V1K = 15, CC = 0).
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
I0 = "__global__ void __launch_bounds__(512, 1) attn8g3_kernel("
I1 = "__global__ void __launch_bounds__(512, 1) attn8y_kernel("


def rep1(a, b, region=False, cnt=1):
    global s
    if region:
        i0 = s.index(I0)
        i1 = s.index(I1)
        mid = s[i0:i1]
        assert mid.count(a) == cnt, (mid.count(a), a[:90])
        s = s[:i0] + mid.replace(a, b) + s[i1:]
        return
    assert s.count(a) == cnt, (s.count(a), a[:90])
    s = s.replace(a, b)


# 1. template parameter (attn8g3 only: its template line is the one right before its __global__ line)
t_old = "int PD3 = G3PD, int FL3 = 0, bool PGF = false>   // PGF: fast tiles with pages > 1;"
assert s.count(t_old) == 1, s.count(t_old)
s = s.replace(t_old, "int PD3 = G3PD, int FL3 = 0, bool PGF = false, int V1K = 15>   // V1K: V1F clusters per KV head; PGF: fast tiles with pages > 1;")

# 2. K = 15 hardcodes in the attn8g3 body
rep1("const int Kp = (V1S || FX) ? 1 : (V1F ? 15 : p.K),", "const int Kp = (V1S || FX) ? 1 : (V1F ? V1K : p.K),", True)
rep1("const int kc = (V1S || FX) ? 0 : (V1F ? cid % 15 : cid % Kp), rest = (V1S || FX) ? cid : (V1F ? cid / 15 : cid / Kp);",
     "const int kc = (V1S || FX) ? 0 : (V1F ? cid % V1K : cid % Kp), rest = (V1S || FX) ? cid : (V1F ? cid / V1K : cid / Kp);\n"
     "  constexpr bool DR = V1F && CC == 1;   // direct reds (no cluster stage)", True)

# 3. no cluster barriers under DR
rep1("""  cluster_arrive();
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {""", """  if constexpr (!DR) cluster_arrive();
  if constexpr (DR) {   // the head's 4 accumulator copies and 4 row-group counters into L2
    if (tid == 32 && q < 4) l2_warm(p.gpart + (size_t)q * ((size_t)p.B * Hkvp * ROWS * PSTR) + (size_t)(b * Hkvp + hkv) * ROWS * PSTR, ROWS * PSTR * 4);
    if (tid == 64 && q == 0) l2_warm(p.counter + (b * Hkvp + hkv) * 4, 16u);
  }
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {""", True)

# 4. warpgroup 0: direct reds instead of the push
rep1("""      // push: row (token 2*cwp + hf, head g) -> CTA row % C (thread pairs trade halves: 16-byte stores)
      cluster_wait();
      const uint32_t rx_base = smem_u32(RX);""", """      if constexpr (DR) {   // C = 1: add (2^m O, 2^m l) of rows (token 2*cwp + hf, head g) to the head's accumulators
        float* gh = p.gpart + (size_t)(kc & 3) * ((size_t)p.B * Hkvp * ROWS * PSTR) + (size_t)(b * Hkvp + hkv) * ROWS * PSTR;   // copy kc % 4
        #pragma unroll
        for (int hf = 0; hf < 2; hf++) {
          const float sc = ex2(m[hf]);
          float* ga = gh + ((2 * cwp + hf) * 8 + g) * PSTR;
          #pragma unroll
          for (int h = 0; h < 4; h++)   // (V^T row order) this thread's dims 16 h + 4 t .. + 3 = o[8h + 2hf], o[8h + 4 + 2hf], o[8h + 1 + 2hf], o[8h + 5 + 2hf]
            red_add_v4(ga + 16 * h + 4 * t, o[8 * h + 2 * hf] * sc, o[8 * h + 4 + 2 * hf] * sc, o[8 * h + 1 + 2 * hf] * sc, o[8 * h + 5 + 2 * hf] * sc);
          if (t == 0) red_add_f32(ga + 64, o[32 + 2 * hf] * sc);
        }
      } else {
      // push: row (token 2*cwp + hf, head g) -> CTA row % C (thread pairs trade halves: 16-byte stores)
      cluster_wait();
      const uint32_t rx_base = smem_u32(RX);""", True)
rep1("""        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
    }
    }
  }
  if (!(tid < (PM3 ? 384 : 128))) cluster_wait();   // the pushing consumers waited before their pushes
""", """        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
      }
    }
    }
  }
  if constexpr (!DR) { if (!(tid < (PM3 ? 384 : 128))) cluster_wait(); }   // the pushing consumers waited before their pushes
""", True)

# 5. skip the rx wait + cluster merge under DR (the ticket and finalize below stay)
rep1("""  mbar_wait(rxbar, 0);
  if (C > 4) {
  // ---- 5. merge this CTA's rows: one warp per row, 4 groups of 8 lanes (8 dims each); group gsub merges""",
     """  if constexpr (!DR) {
  mbar_wait(rxbar, 0);
  if (C > 4) {
  // ---- 5. merge this CTA's rows: one warp per row, 4 groups of 8 lanes (8 dims each); group gsub merges""", True)
rep1("""        if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
      }
    }
  }
  }
  if (Kp == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);""",
     """        if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
      }
    }
  }
  }
  }   // !DR
  if constexpr (DR) {   // four row-group tickets; the last arriver of group rg sums the 4 copies of rows 16 rg .. 16 rg + 15
    __shared__ int s_fl4[4];
    __syncthreads();
    if (tid < 4) s_fl4[tid] = arrive_last(p.counter + (b * Hkvp + hkv) * 4 + tid, Kp);
    __syncthreads();
    const int rg = tid >> 7;
    if (s_fl4[rg] == 0) return;
    const int row = 16 * rg + (wtid >> 3), d8 = tid & 7;
    const size_t cps = (size_t)p.B * Hkvp * ROWS * PSTR;
    float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
    float4 a0[4], a1[4];
    float lv[4];
    #pragma unroll
    for (int c4 = 0; c4 < 4; c4++) {
      a0[c4] = __ldcg(reinterpret_cast<const float4*>(ga + c4 * cps + 8 * d8));
      a1[c4] = __ldcg(reinterpret_cast<const float4*>(ga + c4 * cps + 8 * d8 + 4));
      lv[c4] = __ldcg(ga + c4 * cps + 64);
    }
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, lt = 0.f;
    #pragma unroll
    for (int c4 = 0; c4 < 4; c4++) {
      o[0] += a0[c4].x; o[1] += a0[c4].y; o[2] += a0[c4].z; o[3] += a0[c4].w;
      o[4] += a1[c4].x; o[5] += a1[c4].y; o[6] += a1[c4].z; o[7] += a1[c4].w;
      lt += lv[c4];
      reinterpret_cast<float4*>(ga + c4 * cps + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(ga + c4 * cps + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d8 == 0) ga[c4 * cps + 64] = 0.f;
    }
    const uint4 gv = *reinterpret_cast<const uint4*>(gs + row * 128 + d8 * 16);
    finalize_row8s(p, lt, o, vs, gv, tok0 + (row >> 3), hkv * 8 + (row & 7), d8, true);
    return;
  }
  if (Kp == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);""", True)

# 6. host dispatch: the new V1F instances (only for these (K, C); the (15, 4) default path is unchanged)
anchor = "    const bool w4 = (pt_prefetch >> 40) & 1;\n    if (w4 && ((window == 0 && B == 1 && K == 15"
assert s.count(anchor) == 1
inst = lambda c, k: f"attn8g3_kernel<true, false, true, {c}, false, false, false, false, false, true, false, false, 6, 0, false, {k}>"
s = s.replace(anchor, f"""    if (window == 0 && B == 1 && Hkv == 2 && page_shift == 0 && g3lr && g3deep && (chunk + TILE - 1) / TILE <= 2 * G3S_FULL) {{   // V1F_SPLIT
      if (K == 30 && C == 2) k3 = {inst(2, 30)};
      if (K == 33 && C == 2) k3 = {inst(2, 33)};
      if (K == 60 && C == 1) k3 = {inst(1, 60)};
      if (K == 66 && C == 1) k3 = {inst(1, 66)};
    }}
""" + anchor)

# 7. Python knob
rep1("HEADF_K, HEADF_C = 15, 4   # q_len 8 full attention, batch 1 (head kernel): K clusters of C CTAs per KV head",
     "HEADF_K, HEADF_C = 15, 4   # q_len 8 full attention, batch 1 (head kernel): K clusters of C CTAs per KV head\n"
     "V1F_SPLIT = None   # verify1 full (attn8g3 V1F): (30, 2) / (33, 2) cluster-of-2 merge, (60, 1) / (66, 1) direct reds (no cluster stage)")
rep1("""        K, C = HEADF_K, HEADF_C
        if caps1.get(C, 0) < K * hkv:""", """        K, C = HEADF_K, HEADF_C
        if V1F_SPLIT is not None and hkv == 2 and page == 1 and caps1.get(V1F_SPLIT[1], 0) >= V1F_SPLIT[0] * hkv:
            K, C = V1F_SPLIT
        if caps1.get(C, 0) < K * hkv:""")
s = s.replace('load_inline("muse_attn_v582"', 'load_inline("muse_attn_v600"')
open(dst, "w").write(s)
print("wrote", dst)
