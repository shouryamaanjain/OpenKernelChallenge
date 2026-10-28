# v287 = v276 + (a) attn_kernel sorted mode: the chunk's page-table entries come by 4 TMA bulk copies with their own
# barriers and the bucket histogram counts each piece as it lands (overlapping the DRAM-bound page-table load);
# (b) attn8g3 sliding: G3FL 4 -> 8 (verify16 sliding: 11 tiles per CTA, local -0.25 us).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:90])
    s = s.replace(old, new)
rep("constexpr int G3FL = 4; ", "constexpr int G3FL = 8; ")
a = s.index("__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p, int chunk) {"); z = s.index("// ---------------------------------------------------------------- q_len 8: FP8 wgmma kernel")
k = s[a:z]
def krep(old, new):
    global k
    assert k.count(old) == 1, old[:90]
    k = k.replace(old, new)
krep("""  const uint32_t ptbar = smem_u32(newkv + L * 256 + 72);
  bool ptbulk = false;""", """  const uint32_t ptbar = smem_u32(newkv + L * 256 + 72);
  __shared__ __align__(8) uint64_t ptbars[4];   // sorted mode: one barrier per quarter of the chunk's bulk copy
  constexpr int NPC = 4;
  int pk[NPC + 1];                              // entries [pk[i], pk[i+1]) arrive with piece i (bulk part only)
  bool ptbulk = false;""")
krep("""    const int kb = a1 > a ? (int)((a1 - a) >> 2) : 0;            // entries [0, kb) by the bulk copy
    if (tid == 0) {
      mbar_init(ptbar, 1);
      if (kb > 0) {
        mbar_arrive_expect_tx(ptbar, (uint32_t)(a1 - a0));
        bulk_g2s(smem_u32(reinterpret_cast<int*>(tiles)), reinterpret_cast<const void*>(a0), (uint32_t)(a1 - a0), ptbar);
      } else {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(ptbar) : "memory");
      }
    }""", """    const int kb = a1 > a ? (int)((a1 - a) >> 2) : 0;            // entries [0, kb) by the bulk copy
    // NPC pieces of PB bytes (16-byte multiples): piece i holds raw entries [pk[i], pk[i+1]) (raw starts off bytes in)
    const int off = (int)(a - a0), bytes = kb > 0 ? (int)(a1 - a0) : 0, PB = ((bytes + 16 * NPC - 1) / (16 * NPC)) * 16;
    #pragma unroll
    for (int i = 0; i <= NPC; i++) pk[i] = i == 0 ? 0 : min(kb, max(0, (min(i * PB, bytes) - off) >> 2));
    if (tid == 0) {
      #pragma unroll
      for (int i = 0; i < NPC; i++) {
        const uint32_t bi = smem_u32(&ptbars[i]);
        const int lo = i * PB, hi = min((i + 1) * PB, bytes);
        mbar_init(bi, 1);
        if (hi > lo) {
          mbar_arrive_expect_tx(bi, (uint32_t)(hi - lo));
          bulk_g2s(smem_u32(reinterpret_cast<int*>(tiles)) + lo, reinterpret_cast<const void*>(a0 + lo), (uint32_t)(hi - lo), bi);
        } else {
          asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(bi) : "memory");
        }
      }
    }""")
krep("""  if (ptbulk) {
    __syncthreads();   // the barrier's init is visible to every thread
    mbar_wait(ptbar, 0);
  }
  if (STAGES == 3 && srt) {
    // whole tiles of this CTA's cached keys [p0, p0 + ns) are reordered by page bucket (256 buckets, warp-private
    // counts: few same-address conflicts per atomic instruction, none across warps); the rest keep their order
    const int vis = (p.page_shift == 0) ? min(min(s, maxpos), p1) - p0 : 0;
    const int ns = max(0, min(ntiles, vis / TILE)) * TILE, n = ntiles * TILE;
    for (int k = ns + tid; k < n; k += NTHR) sbuf[k] = raw[k];
    int* wh = hist + 256 * warp;
    for (int k = lane; k < 256; k += 32) wh[k] = 0;
    __syncwarp();
    const int bsh = p.bshift;
    #pragma unroll 4
    for (int k = warp * 32 + lane; k < ns; k += NTHR) atomicAdd(&wh[raw[k] >> bsh], 1);
    __syncthreads();""", """  if (ptbulk) __syncthreads();   // the barriers' inits are visible to every thread
  if (STAGES == 3 && srt) {
    // whole tiles of this CTA's cached keys [p0, p0 + ns) are reordered by page bucket (256 buckets, warp-private
    // counts: few same-address conflicts per atomic instruction, none across warps); the rest keep their order.
    // Bulk mode: each quarter of the chunk is counted as soon as its copy lands.
    const int vis = (p.page_shift == 0) ? min(min(s, maxpos), p1) - p0 : 0;
    const int ns = max(0, min(ntiles, vis / TILE)) * TILE, n = ntiles * TILE;
    int* wh = hist + 256 * warp;
    for (int k = lane; k < 256; k += 32) wh[k] = 0;
    __syncwarp();
    const int bsh = p.bshift;
    int kdone = 0;
    if (ptbulk) {
      #pragma unroll 1
      for (int i = 0; i < NPC; i++) {
        mbar_wait(smem_u32(&ptbars[i]), 0);
        const int hi = min(pk[i + 1], ns);
        #pragma unroll 4
        for (int k = kdone + warp * 32 + lane; k < hi; k += NTHR) atomicAdd(&wh[raw[k] >> bsh], 1);
        kdone = max(kdone, hi);
      }
    }
    #pragma unroll 4
    for (int k = kdone + warp * 32 + lane; k < ns; k += NTHR) atomicAdd(&wh[raw[k] >> bsh], 1);
    for (int k = ns + tid; k < n; k += NTHR) sbuf[k] = raw[k];
    __syncthreads();""")
s = s[:a] + k + s[z:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
