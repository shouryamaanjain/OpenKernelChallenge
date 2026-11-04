# timing-only debug build of v600's V1F paths: stage selector p.hsu = V1F_DBG (host bits 36-39, L=8 headf only):
#   0 normal | 1 DR: no reds (WRONG output) | 2 return right after the consumer loop | 3 return after the in-CTA 3-way merge
#   4 return after the reds / cluster stage (before the ticket) | 5 return after the ticket (before the finalize)
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
I0, I1 = "__global__ void __launch_bounds__(512, 1) attn8g3_kernel(", "__global__ void __launch_bounds__(512, 1) attn8y_kernel("
def rep1(a, b, region=False):
    global s
    if region:
        i0 = s.index(I0); i1 = s.index(I1)
        mid = s[i0:i1]; assert mid.count(a) == 1, (mid.count(a), a[:80]); s = s[:i0] + mid.replace(a, b) + s[i1:]; return
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
rep1("""    p.pt_prefetch = pt_prefetch & 1;
    const bool g3fx = window != 0 && K == 1 && Hkv == 2 && page_shift == 0 && rope;""",
     """    p.pt_prefetch = pt_prefetch & 1;
    p.hsu = (int)((pt_prefetch >> 36) & 15);
    const bool g3fx = window != 0 && K == 1 && Hkv == 2 && page_shift == 0 && rope;""")
rep1("        float* gh = p.gpart + (size_t)(kc & 3) * ((size_t)p.B * Hkvp * ROWS * PSTR) + (size_t)(b * Hkvp + hkv) * ROWS * PSTR;   // copy kc % 4\n",
     "        float* gh = p.gpart + (size_t)(kc & 3) * ((size_t)p.B * Hkvp * ROWS * PSTR) + (size_t)(b * Hkvp + hkv) * ROWS * PSTR;   // copy kc % 4\n        if (p.hsu != 1)\n")
# stage 2: after the loop (consumers before the 3-way merge; the gatherer at the common tail)
rep1("""    // ---- 4c. the three partials meet in the (free) ring: consumers 1, 2 store (O, l, m), consumer 0 merges and pushes
    named_bar(7, 384);   // every tile consumed: the ring is free""", """    // ---- 4c. the three partials meet in the (free) ring: consumers 1, 2 store (O, l, m), consumer 0 merges and pushes
    if (p.hsu == 2) return;
    named_bar(7, 384);   // every tile consumed: the ring is free""", True)
# stage 3: after the 3-way merge (WG0 before its push / reds; WG1, WG2 after the second barrier)
rep1("""      if constexpr (DR) {   // C = 1: add (2^m O, 2^m l)""", """      if (p.hsu == 3) return;
      if constexpr (DR) {   // C = 1: add (2^m O, 2^m l)""")
rep1("  if constexpr (!DR) { if (!(tid < (PM3 ? 384 : 128))) cluster_wait(); }",
     "  if (p.hsu == 2 || (p.hsu == 3 && tid >= 128)) return;\n  if constexpr (!DR) { if (!(tid < (PM3 ? 384 : 128))) cluster_wait(); }")
# stage 4: after the reds (DR) / cluster merge + reds (default), before the ticket
rep1("""  }   // !DR
  if constexpr (DR) {   // four row-group tickets""", """  }   // !DR
  if (p.hsu == 4) return;
  if constexpr (DR) {   // four row-group tickets""")
# stage 5: after the ticket
rep1("""    if (tid < 4) s_fl4[tid] = arrive_last(p.counter + (b * Hkvp + hkv) * 4 + tid, Kp);
    __syncthreads();""", """    if (tid < 4) s_fl4[tid] = arrive_last(p.counter + (b * Hkvp + hkv) * 4 + tid, Kp);
    __syncthreads();
    if (p.hsu == 5) return;""")
rep1("""  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);
  __syncthreads();
  if (s_flag[0] == 0) return;""", """  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);
  __syncthreads();
  if (p.hsu == 5) return;
  if (s_flag[0] == 0) return;""", True)
rep1("""    const int rg = tid >> 7;
    if (s_fl4[rg] == 0) return;""", """    const int rg = tid >> 7;
    if (s_fl4[rg] == 0) return;
    if (p.hsu == 8) return;""")
rep1("""      a0[c4] = __ldcg(reinterpret_cast<const float4*>(ga + c4 * cps + 8 * d8));
      a1[c4] = __ldcg(reinterpret_cast<const float4*>(ga + c4 * cps + 8 * d8 + 4));
      lv[c4] = __ldcg(ga + c4 * cps + 64);""", """      if (p.hsu == 6) { a0[c4] = make_float4(1.f, 1.f, 1.f, 1.f); a1[c4] = a0[c4]; lv[c4] = 1.f; continue; }
      a0[c4] = __ldcg(reinterpret_cast<const float4*>(ga + c4 * cps + 8 * d8));
      a1[c4] = __ldcg(reinterpret_cast<const float4*>(ga + c4 * cps + 8 * d8 + 4));
      lv[c4] = __ldcg(ga + c4 * cps + 64);""")
rep1("""      lt += lv[c4];
      reinterpret_cast<float4*>(ga + c4 * cps + 8 * d8)[0]""", """      lt += lv[c4];
      if (p.hsu == 7) continue;
      reinterpret_cast<float4*>(ga + c4 * cps + 8 * d8)[0]""")
rep1("V1F_SPLIT = None   #", "V1F_DBG = 0\nV1F_SPLIT = None   #")
rep1("                  | (2048 if (headf and DEEP_HEADF) else 0)\n", "                  | (2048 if (headf and DEEP_HEADF) else 0)\n                  | (((V1F_DBG & 15) << 36) if (headf and length == 8) else 0)\n")
s = s.replace('load_inline("muse_attn_v600"', 'load_inline("muse_attn_v601d"')
open(dst, "w").write(s)
print("wrote", dst)
