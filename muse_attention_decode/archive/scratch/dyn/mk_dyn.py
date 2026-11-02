# v514 = v499 + attn8y DYN (template flag; host bit 54, Python G3_W128_DYN): dynamic tile -> warpgroup assignment inside the CTA.
# Each consumer warpgroup claims its next tile one ahead from a shared counter (smem atomicAdd by its first thread, published by the
# warpgroup barrier it already has), instead of the static w, w + 3, ... (v1f: 10.4 tiles of 128 per CTA -> 4 / 4 / 3, plus a
# 1-1.5 us start skew between the warpgroups).
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v499.py").read()
Y0 = "__global__ void __launch_bounds__(512, 1) attn8y_kernel(Params p, int chunk) {"
def rep(old, new, cnt=1, region=None):
    global src
    if region:
        i0 = src.index(region); i1 = src.index("\n}\n", i0)
        seg = src[i0:i1]
        n = seg.count(old); assert n == cnt, (n, old[:90])
        src = src[:i0] + seg.replace(old, new) + src[i1:]
    else:
        n = src.count(old); assert n == cnt, (n, old[:90])
        src = src.replace(old, new)
rep("template <int GSW_, int IDXN, bool ER = false, bool F1Y = false, int CC = 4>   // ring slots (GSW_ - 1 in flight), entry buffer (ints);",
    "template <int GSW_, int IDXN, bool ER = false, bool F1Y = false, int CC = 4, bool DYN = false>   // DYN: dynamic tile -> warpgroup claims; ring slots (GSW_ - 1 in flight), entry buffer (ints);")
# shared counter + init before the prologue's CTA barrier
rep("""  fence_async_smem();
  __syncthreads();
""", """  if (DYN && tid == 0) s_tc = 3;   // tiles 0..2 are the warpgroups' first ones
  fence_async_smem();
  __syncthreads();
""", region=Y0)
rep("""  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;""",
    """  __shared__ int s_tc, s_nx[3][2];   // DYN: next unclaimed tile; each warpgroup's claimed next tile (double-buffered by iteration)
  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;""", region=Y0)
rep("""    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      const uint32_t sV = ring_u + (it % GSW) * GWSLOT + TW * 64;""", """    int it = w, itc = 0;
    #pragma unroll 1
    while (it < ntiles) {
      int nx = it + 3;
      if (DYN && wtid == 0) s_nx[w][itc & 1] = atomicAdd(&s_tc, 1);   // claim the next tile one ahead
      const uint32_t sV = ring_u + (it % GSW) * GWSLOT + TW * 64;""", region=Y0)
rep("""        named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
        if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GSW));
      }
      fence_u4(pr[0]); fence_u4(pr[1]); fence_u4(pr[2]); fence_u4(pr[3]);""", """        named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
        if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GSW));
        if (DYN) nx = *reinterpret_cast<volatile int*>(&s_nx[w][itc & 1]);   // published by the barrier above
      }
      fence_u4(pr[0]); fence_u4(pr[1]); fence_u4(pr[2]); fence_u4(pr[3]);""", region=Y0)
rep("""      issue_qk(it + 3, F1Y && !ER);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u32a(sh);
      fence_u4(pr[0]); fence_u4(pr[1]); fence_u4(pr[2]); fence_u4(pr[3]);
    }""", """      issue_qk(nx, F1Y && !ER);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u32a(sh);
      fence_u4(pr[0]); fence_u4(pr[1]); fence_u4(pr[2]); fence_u4(pr[3]);
      it = nx;
      itc++;
    }""", region=Y0)
rep("""      auto kw = C == 2 ? attn8y_kernel<GSW, 2 * GSW * TW, false, false, 2>
                       : (c11 ? attn8y_kernel<GSW11, IDX11> : attn8y_kernel<GSW, 2 * GSW * TW>);   // (G3_F1's single-fence variant: slower here)""",
    """      const bool dyn = (pt_prefetch >> 54) & 1;   // G3_W128_DYN
      auto kw = C == 2 ? attn8y_kernel<GSW, 2 * GSW * TW, false, false, 2>
                       : (c11 ? (dyn ? attn8y_kernel<GSW11, IDX11, false, false, 4, true> : attn8y_kernel<GSW11, IDX11>)
                              : (dyn ? attn8y_kernel<GSW, 2 * GSW * TW, false, false, 4, true> : attn8y_kernel<GSW, 2 * GSW * TW>));   // (G3_F1's single-fence variant: slower here)""")
rep("""                  | ((1 << 47) if (G3_W128 and headf and length == 8 and batch == 1) else 0)""",
    """                  | ((1 << 47) if (G3_W128 and headf and length == 8 and batch == 1) else 0)
                  | ((1 << 54) if (G3_W128_DYN and headf and length == 8 and batch == 1) else 0)""")
rep("""G3_WS = True            # verify16/32 sliding on attn8ys (128-key tiles, K = 1, C = 3 / 2; bit 48)""",
    """G3_WS = True            # verify16/32 sliding on attn8ys (128-key tiles, K = 1, C = 3 / 2; bit 48)
G3_W128_DYN = False     # attn8y: dynamic tile -> warpgroup claims inside the CTA (bit 54)""")
rep('load_inline("muse_attn_v499"', 'load_inline("muse_attn_v514"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v514.py", "w").write(src)
print("ok", len(src))
