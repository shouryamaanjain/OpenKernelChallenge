# v521 = v501 + SLIDE_TLB (host bit 53): decode16/32 sliding (attn_kernel FX instances) get a TLB warm-up at entry -- the K / V
# pools' and the page table's 2 MB pages spread over the grid's CTAs (one L2 prefetch each, 0-2 per CTA), issued with the length.
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v501.py").read()
def rep(old, new, cnt=1):
    global src
    n = src.count(old); assert n == cnt, (n, old[:90]); src = src.replace(old, new)
rep("DEVI void l2_warm(const void* a, uint32_t bytes) {",
    """DEVI void tlb_warm_dist(const Params& p, int tid) {   // the pools' and page table's 2 MB pages spread over the grid's CTAs
  const int npk = (int)(((size_t)p.B * p.max_pages * 128 + (2u << 20) - 1) >> 21);         // per pool (2 KV heads x 64 B)
  const int npt = (int)(((size_t)p.B * p.max_pages * 4 + (2u << 20) - 1) >> 21);           // page table
  const int ncta = gridDim.x * gridDim.y, ci = blockIdx.y * gridDim.x + blockIdx.x;
  for (int k = ci + ncta * tid; k < 2 * npk + npt; k += ncta * (int)blockDim.x) {
    const uint8_t* a = k < 2 * npk ? ((k & 1) ? p.v_cache : p.k_cache) + ((size_t)(k >> 1) << 21)
                                   : reinterpret_cast<const uint8_t*>(p.page_table) + ((size_t)(k - 2 * npk) << 21);
    asm volatile("prefetch.global.L2 [%0];\\n" :: "l"(a));
  }
}
DEVI void l2_warm(const void* a, uint32_t bytes) {""")
rep("  if constexpr (TLBW) tlb_warm<false>(p, 1, 2, tid);   // (an L2 prefetch: a real load's result register re-schedules the D1F loop)",
    "  if constexpr (TLBW) { if constexpr (FX != 0) tlb_warm_dist(p, tid); else tlb_warm<false>(p, 1, 2, tid); }   // (an L2 prefetch: a real load's result register re-schedules the D1F loop)")
# instances: d16s 3 stages, d32s 2 stages with the warm-up
rep("  if (l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 2, true, false, false, false, false, 7, 1>;   // decode32 sliding, 2 stages",
    """  if (l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 2, true, false, false, false, false, 7, 1>;   // decode32 sliding, 2 stages
  if (((pt_prefetch >> 53) & 1) && l1st == 3 && window != 0 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 8) kern = attn_kernel<1, 3, true, false, false, false, false, 8, 1, false, true>;   // + TLB warm-up (SLIDE_TLB)
  if (((pt_prefetch >> 53) & 1) && l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 2, true, false, false, false, false, 7, 1, false, true>;   // + TLB warm-up (SLIDE_TLB)""")
rep("SLIDE_ST2 = (32,)       # decode16/32 sliding: 2-stage tile ring for these batch sizes (bit 13)",
    "SLIDE_ST2 = (32,)       # decode16/32 sliding: 2-stage tile ring for these batch sizes (bit 13)\nSLIDE_TLB = True        # decode16/32 sliding: TLB warm-up of the K / V pools and page table at entry, spread over the CTAs (bit 53)")
rep("""                  | (8192 if (length == 1 and cfg["window"] and batch in SLIDE_ST2 and page == 1 and hkv == 2 and cfg["rope_theta"] and C in (7, 8) and not oneh) else 0)""",
    """                  | (8192 if (length == 1 and cfg["window"] and batch in SLIDE_ST2 and page == 1 and hkv == 2 and cfg["rope_theta"] and C in (7, 8) and not oneh) else 0)
                  | ((1 << 53) if (SLIDE_TLB and length == 1 and cfg["window"] and batch in (16, 32) and page == 1 and hkv == 2 and cfg["rope_theta"] and C in (7, 8) and not oneh) else 0)""")
rep('load_inline("muse_attn_v501"', 'load_inline("muse_attn_v521"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v521.py", "w").write(src)
print("ok", len(src))
