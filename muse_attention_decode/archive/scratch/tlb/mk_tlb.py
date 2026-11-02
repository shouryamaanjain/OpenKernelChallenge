# v506 = v499 + lean1s / lean8s TLB warm-up options (VAR bit 2048: real loads; 4096: L2 prefetches as v494): every CTA issues one L2 prefetch per 2 MB page of the
# K and V pools right after the length load (page walks overlap the length -> entries chain). For an H200 A/B if probe38 shows a
# large real-vs-small-pool gap on d1s / v1s (TLB reach). Defaults unchanged (LEAN_D1S_VAR 3, LEAN_V1S_VAR 67).
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v499.py").read()
def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:100])
    src = src.replace(old, new)
rep("DEVI void l2_warm(const void* a, uint32_t bytes) {",
    """template <bool LD>   // LD: a real 4-byte load (the page walk surely happens; result unused), else an L2 prefetch
DEVI void tlb_warm(const Params& p, int nb, int hkv, int tid) {   // one access per 2 MB page of the K and V pools
  const size_t bytes = (size_t)nb * p.max_pages * hkv * 64;
  const int npg = (int)((bytes + (2u << 20) - 1) >> 21);
  if (tid < 2 * npg) {
    const uint8_t* a = ((tid & 1) ? p.v_cache : p.k_cache) + ((size_t)(tid >> 1) << 21);
    if (LD) { uint32_t v; asm volatile("ld.global.nc.u32 %0, [%1];\\n" : "=r"(v) : "l"(a)); }
    else asm volatile("prefetch.global.L2 [%0];\\n" :: "l"(a));
  }
}
DEVI void l2_warm(const void* a, uint32_t bytes) {""")
# lean8s: after the length load
rep("""  const int P = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (PTB) {   // the request's page-table row into L2 by bulk prefetches (one slice per CTA) while the length is in flight
    if (tid == 0) {
      const int ncta = 2 * p.Hkv * 16""", """  const int P = __ldg(p.seq_lens + b);
  if (VAR & 6144) tlb_warm<(VAR & 2048) != 0>(p, 1, p.Hkv, tid);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (PTB) {   // the request's page-table row into L2 by bulk prefetches (one slice per CTA) while the length is in flight
    if (tid == 0) {
      const int ncta = 2 * p.Hkv * 16""")
# lean1s: after the length load
rep("""  const int P = __ldg(p.seq_lens + b);
  if (PTB && tid == 0) {   // the request's page-table row into L2 by bulk prefetches (one slice per CTA) while the length is in flight""",
    """  const int P = __ldg(p.seq_lens + b);
  if (VAR & 6144) tlb_warm<(VAR & 2048) != 0>(p, 1, 2, tid);
  if (PTB && tid == 0) {   // the request's page-table row into L2 by bulk prefetches (one slice per CTA) while the length is in flight""")
rep("""  auto kern = var == 131 ? lean8s_kernel<131> : var == 67 ? lean8s_kernel<67> :""",
    """  auto kern = var == 2115 ? lean8s_kernel<2115> : var == 4163 ? lean8s_kernel<4163> : var == 131 ? lean8s_kernel<131> : var == 67 ? lean8s_kernel<67> :""")
rep("""  auto kern = var == 67 ? lean1s_kernel<67> :""", """  auto kern = var == 2051 ? lean1s_kernel<2051> : var == 4099 ? lean1s_kernel<4099> : var == 2115 ? lean1s_kernel<2115> : var == 67 ? lean1s_kernel<67> :""")
rep('load_inline("muse_attn_v499"', 'load_inline("muse_attn_v507"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v507.py", "w").write(src)
print("ok", len(src))

# ---- stage 2: the batch-1 full-attention kernels too (decode1 full = attn_kernel D1F instance, verify1 full = attn8y): template
# TLBW instances selected by host bit 25 (Python B1F_TLB), real loads; existing instances keep their code.
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v507.py").read()
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false>   // STAGES:",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false, bool TLBW = false>   // TLBW: TLB warm-up of the K / V pools at entry; STAGES:")
rep("""  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if constexpr (HS) {""", """  const int s = __ldg(p.seq_lens + b);
  if constexpr (TLBW) tlb_warm<false>(p, 1, 2, tid);   // (an L2 prefetch: a real load's result register re-schedules the D1F loop)
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if constexpr (HS) {""")
rep("""    kern = ((pt_prefetch >> 31) & 1) ? (tcm ? attn_kernel<1, 3, true, false, false, false, true, 0, 0, true> : attn_kernel<1, 3, false, false, false, false, true, 0, 0, true>)
                                     : (tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>);""",
    """    kern = ((pt_prefetch >> 31) & 1) ? (tcm ? attn_kernel<1, 3, true, false, false, false, true, 0, 0, true> : attn_kernel<1, 3, false, false, false, false, true, 0, 0, true>)
                                     : (((pt_prefetch >> 25) & 1) ? (tcm ? attn_kernel<1, 3, true, false, false, false, true, 0, 0, false, true> : attn_kernel<1, 3, false, false, false, false, true, 0, 0, false, true>)
                                                                  : (tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>));   // bit 25: TLB warm-up""")
# attn8y
i0 = src.index("__global__ void __launch_bounds__(512, 1) attn8y_kernel(Params p, int chunk) {")
tl = src.rfind("template <", 0, i0)
print("attn8y template:", src[tl:i0].strip()[:200])
rep("template <int GSW_, int IDXN, bool ER = false, bool F1Y = false, int CC = 4>   // ring slots (GSW_ - 1 in flight), entry buffer (ints);",
    "template <int GSW_, int IDXN, bool ER = false, bool F1Y = false, int CC = 4, bool TLBW = false>   // TLBW: TLB warm-up at entry; ring slots (GSW_ - 1 in flight), entry buffer (ints);")
k0 = src.index("__global__ void __launch_bounds__(512, 1) attn8y_kernel(Params p, int chunk) {")
k1 = src.index("\n}\n", k0)
body = src[k0:k1]
old = "  const int s = __ldg(p.seq_lens + b);\n"
assert body.count(old) == 1
body = body.replace(old, old + "  if constexpr (TLBW) tlb_warm<true>(p, 1, 2, tid);\n")
src = src[:k0] + body + src[k1:]
rep("""      auto kw = C == 2 ? attn8y_kernel<GSW, 2 * GSW * TW, false, false, 2>
                       : (c11 ? attn8y_kernel<GSW11, IDX11> : attn8y_kernel<GSW, 2 * GSW * TW>);   // (G3_F1's single-fence variant: slower here)""",
    """      const bool tlbw = (pt_prefetch >> 25) & 1;   // TLB warm-up (B1F_TLB)
      auto kw = C == 2 ? attn8y_kernel<GSW, 2 * GSW * TW, false, false, 2>
                       : (c11 ? (tlbw ? attn8y_kernel<GSW11, IDX11, false, false, 4, true> : attn8y_kernel<GSW11, IDX11>)
                              : (tlbw ? attn8y_kernel<GSW, 2 * GSW * TW, false, false, 4, true> : attn8y_kernel<GSW, 2 * GSW * TW>));   // (G3_F1's single-fence variant: slower here)""")
rep("""                  | ((1 << 47) if (G3_W128 and headf and length == 8 and batch == 1) else 0)""",
    """                  | ((1 << 47) if (G3_W128 and headf and length == 8 and batch == 1) else 0)
                  | ((1 << 25) if (B1F_TLB and batch == 1 and not cfg["window"] and page == 1 and hkv == 2) else 0)""")
rep("""G3_WS = True            # verify16/32 sliding on attn8ys (128-key tiles, K = 1, C = 3 / 2; bit 48)""",
    """G3_WS = True            # verify16/32 sliding on attn8ys (128-key tiles, K = 1, C = 3 / 2; bit 48)
B1F_TLB = False         # decode1 / verify1 full (attn_kernel D1F, attn8y): TLB warm-up of the K / V pools at entry (bit 25)""")
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v507.py", "w").write(src)
print("stage2 ok", len(src))
