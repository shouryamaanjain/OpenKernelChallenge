# v512 = v499 + lean1s VT (VAR bit 512 -> instance 515): the value half rows come through TMA 1-D bulk copies (one 64-byte copy per
# key slot, completing on a per-warp mbarrier) while the keys keep the LSU loads -> two request paths for the K/V burst (the
# value loads cost ~0.3 us of per-SM request issue in the K-only ablation).
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v499.py").read()
L0 = "__global__ void __launch_bounds__(L1_NT, 1) lean1s_kernel(Params p) {"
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
rep("""  const bool last = rank == 15, owner = rank < 8, xn = last && warp == 7;
""", """  const bool last = rank == 15, owner = rank < 8, xn = last && warp == 7;
  const uint32_t vbar = smem_u32(reinterpret_cast<uint64_t*>(STG) + warp);   // VT: the warp's value-copy barrier (STG is free without VAR 4)
  if (VAR & 512) { if (lane == 0) mbar_init(vbar, 1); __syncwarp(); }
""", region=L0)
rep("""    } else if (ent[i] >= 0) {
      kr[i] = lv_ldg128(p.k_cache + ((size_t)ent[i] * 2 + kh) * 64 + 16 * gc);
      vr[i] = lv_ldg128(p.v_cache + ((size_t)ent[i] * 2 + kh) * 64 + 16 * gc);
    } else {""", """    } else if (VAR & 512) {   // keys by the LSU; values by TMA bulk copies (lane gc == 0 of each slot)
      kr[i] = ent[i] >= 0 ? lv_ldg128(p.k_cache + ((size_t)ent[i] * 2 + kh) * 64 + 16 * gc) : make_uint4(0, 0, 0, 0);
      if (i == 0) {
        const unsigned m0 = __ballot_sync(0xffffffffu, gc == 0 && ent[0] >= 0), m1 = __ballot_sync(0xffffffffu, gc == 0 && ent[1] >= 0);
        if (lane == 0) mbar_arrive_expect_tx(vbar, 64u * (uint32_t)(__popc(m0) + __popc(m1)));
        __syncwarp();
      }
      if (gc == 0 && ent[i] >= 0)
        bulk_g2s(smem_u32(KVS + warp * 1024 + (8 * i + g) * 64), p.v_cache + ((size_t)ent[i] * 2 + kh) * 64, 64u, vbar);
    } else if (ent[i] >= 0) {
      kr[i] = lv_ldg128(p.k_cache + ((size_t)ent[i] * 2 + kh) * 64 + 16 * gc);
      vr[i] = lv_ldg128(p.v_cache + ((size_t)ent[i] * 2 + kh) * 64 + 16 * gc);
    } else {""", region=L0)
rep("""  // ---- 4. the warp's gathered rows as f16 tiles (read only by this warp)
  if (VAR & 8) {   // this thread's own copies landed (no cross-lane dependency)""", """  // ---- 4. the warp's gathered rows as f16 tiles (read only by this warp)
  if (VAR & 512) {   // the warp's value copies landed
    mbar_wait(vbar, 0);
    #pragma unroll
    for (int i = 0; i < 2; i++)
      vr[i] = ent[i] >= 0 ? *reinterpret_cast<const uint4*>(KVS + warp * 1024 + (8 * i + g) * 64 + 16 * gc) : make_uint4(0, 0, 0, 0);
  }
  if (VAR & 8) {   // this thread's own copies landed (no cross-lane dependency)""", region=L0)
rep("""  auto kern = var == 67 ? lean1s_kernel<67> :""", """  auto kern = var == 515 ? lean1s_kernel<515> : var == 67 ? lean1s_kernel<67> :""")
rep('load_inline("muse_attn_v499"', 'load_inline("muse_attn_v512"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v512.py", "w").write(src)
print("ok", len(src))
