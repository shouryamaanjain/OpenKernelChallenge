# v538 = v535 + SP1 (attn_kernel template bool, host bit 50): speculative decode softmax in tile_l1 for d16s / d32s (FX sliding
# instances) and d1f (D1F): the reference m only moves when some score of the warp exceeds it by > 4 log2 units (P' <= 2^12 in
# f16, l / O in f32); otherwise no quad/warp max shuffles, no rescale vote work, P' from the current m.
src = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v535.py').read()
def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:100])
    src = src.replace(old, new)
rep("template <int NM = 2>   // m-tiles of 16 keys\nDEVI void tile_l1(", "template <int NM = 2, bool SP1 = false>   // m-tiles of 16 keys; SP1: speculative reference\nDEVI void tile_l1(")
old_blk = """  float mn[2];
  bool grow = false;
  #pragma unroll
  for (int c = 0; c < 2; c++) {
    float mx = fmaxf(fmaxf(s[0][c], s[0][c + 2]), fmaxf(s[1][c], s[1][c + 2]));
    #pragma unroll
    for (int mi = 2; mi < NM; mi++) mx = fmaxf(mx, fmaxf(s[mi][c], s[mi][c + 2]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    mn[c] = fmaxf(A.m[c], mx * cs);
    grow |= mn[c] > A.m[c];
  }
  if (__any_sync(0xffffffffu, grow)) {
"""
new_blk = """  float mn[2];
  bool grow = false;
  #pragma unroll
  for (int c = 0; c < 2; c++) {
    float mx = fmaxf(fmaxf(s[0][c], s[0][c + 2]), fmaxf(s[1][c], s[1][c + 2]));
    #pragma unroll
    for (int mi = 2; mi < NM; mi++) mx = fmaxf(mx, fmaxf(s[mi][c], s[mi][c + 2]));
    if constexpr (SP1) {   // speculative: only a jump of > 4 log2 units over the reference needs the full reduction
      mn[c] = mx;
      grow |= !(mx * cs <= A.m[c] + 4.f);
    } else {
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
      mn[c] = fmaxf(A.m[c], mx * cs);
      grow |= mn[c] > A.m[c];
    }
  }
  if (__any_sync(0xffffffffu, grow)) {
    if constexpr (SP1) {   // the full reduction (rare)
      #pragma unroll
      for (int c = 0; c < 2; c++) {
        float mx = mn[c];
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        mn[c] = fmaxf(A.m[c], mx * cs);
      }
    }
"""
rep(old_blk, new_blk)
rep("      if (!ONEH || warp < 2) tile_l1(tile, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (ONEH ? warp : warp >> 1), g, t);",
    "      if (!ONEH || warp < 2) tile_l1<2, SP1>(tile, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (ONEH ? warp : warp >> 1), g, t);")
t_old = "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false, bool TLBW = false>"
rep(t_old, t_old[:-1] + ", bool SP1 = false>", 1)
rep("if (l1st == 3 && window != 0 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 8) kern = attn_kernel<1, 3, true, false, false, false, false, 8, 1>;",
    "if (l1st == 3 && window != 0 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 8) kern = ((pt_prefetch >> 50) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 8, 1, false, false, true> : attn_kernel<1, 3, true, false, false, false, false, 8, 1>;")
rep("if (l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 2, true, false, false, false, false, 7, 1>;",
    "if (l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = ((pt_prefetch >> 50) & 1) ? attn_kernel<1, 2, true, false, false, false, false, 7, 1, false, false, true> : attn_kernel<1, 2, true, false, false, false, false, 7, 1>;")
rep(": (tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>));   // bit 25: TLB warm-up",
    ": (((pt_prefetch >> 50) & 1) ? (tcm ? attn_kernel<1, 3, true, false, false, false, true, 0, 0, false, false, true> : attn_kernel<1, 3, false, false, false, false, true, 0, 0, false, false, true>) : (tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>)));   // bit 25: TLB warm-up")
rep("Q_SPEC = True            # ... with the speculative softmax (P' at the current reference, one overflow vote; bit 51)\n",
    "Q_SPEC = True            # ... with the speculative softmax (P' at the current reference, one overflow vote; bit 51)\nL1_SPEC = True           # decode tiles (tile_l1): speculative reference (d16s / d32s FX instances, d1f D1F; bit 50)\n")
rep("                  | ((1 << 51) if (Q_SPEC and Q_PIPE and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_PIPE_BATCHES and batch in SPLITPROD_BATCHES) else 0)\n",
    "                  | ((1 << 51) if (Q_SPEC and Q_PIPE and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_PIPE_BATCHES and batch in SPLITPROD_BATCHES) else 0)\n"
    "                  | ((1 << 50) if (L1_SPEC and length == 1) else 0)\n")
rep('"muse_attn_v535"', '"muse_attn_v538"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v538.py', 'w').write(src)
print("sub_v538.py", len(src.encode()))
