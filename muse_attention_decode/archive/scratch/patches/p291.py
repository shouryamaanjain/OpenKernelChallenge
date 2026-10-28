# v291 = v276 + hidden sort for q_len 1 full attention in sorted mode (decode16/32 full): an attn_kernel<1, 3, *, false,
# true> instance with 4 extra sorter warps (block 256). The sorters bucket-sort the chunk's page-table entries from tile
# HSU on (read twice from global memory: count, then scatter into sbuf) while the 4 compute warps stream tiles 0..HSU-1
# in position order (unsorted page-table path); the compute warps sync once (named barrier 14) before their first sorted
# tile's entries. In this instance every CTA-wide barrier of the compute warps is a 128-thread named barrier (15).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)
rep("""template <int L, int STAGES, bool TCM, bool ONEH = false>   // STAGES: tile ring depth (STAGES - 1 tiles of gathers in flight); TCM: tensor-core merge;""",
    """constexpr int HSU = 16;   // hidden sort: tiles streamed in position order while the sorter warps sort the rest
template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false>   // STAGES: tile ring depth (STAGES - 1 tiles of gathers in flight); TCM: tensor-core merge;""")
rep("""__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p, int chunk) {
  TOUCH_PARAMS();""", """// HS: hidden sort (sorted mode, page 1): 4 sorter warps (threads NTHR..2 NTHR-1) sort the chunk's entries from tile HSU on
__global__ void __launch_bounds__(2 * NTHR, 2) attn_kernel(Params p, int chunk) {
  TOUCH_PARAMS();""")
a = s.index("__global__ void __launch_bounds__(2 * NTHR, 2) attn_kernel(Params p, int chunk) {")
z = s.index("// ---------------------------------------------------------------- q_len 8: FP8 wgmma kernel")
k = s[a:z]
def krep(old, new, cnt=1):
    global k
    n = k.count(old)
    assert n == cnt, (n, old[:100])
    k = k.replace(old, new)
# sorter warps branch right after the length / scales / page-table row pointer
krep("""  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.K > 1 && tid == 32 && q == 0) {   // the group's accumulators and counters into L2""", """  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if constexpr (HS) {
    if (tid >= NTHR) {   // ---- hidden sort: bucket-sort the chunk's entries [HSU * TILE, ns) into sbuf (warp-private counts)
      int* sbuf_ = reinterpret_cast<int*>(kvstg + NKV * 128);
      int* hs_all = sbuf_ + p.sortn;
      const int st = tid - NTHR, sw = st >> 5;
      const int maxpos_ = p.max_pages;   // page 1
      const int p0_ = q * chunk;
      int nt = (chunk + TILE - 1) / TILE;
      const int p1_ = min(p0_ + chunk, s + L);
      nt = min(nt, (max(0, p1_ - p0_) + TILE - 1) / TILE);
      const int vis = min(min(s, maxpos_), p1_) - p0_;
      const int ns = max(0, min(nt, vis / TILE)) * TILE, n = nt * TILE;
      const int k0 = min(HSU * TILE, ns);
      int* hs = hs_all + 256 * sw;
      for (int c = lane; c < 256; c += 32) hs[c] = 0;
      __syncwarp();
      const int bsh = p.bshift;
      #pragma unroll 8
      for (int kk = k0 + st; kk < ns; kk += NTHR) {
        const int pos = p0_ + kk;
        atomicAdd(&hs[(pos < maxpos_ ? __ldg(ptab + pos) : 0) >> bsh], 1);
      }
      named_bar(13, NTHR);
      #pragma unroll
      for (int rep = 0; rep < 2; rep++) {
        const int c = st + 128 * rep;
        hs_all[1024 + c] = hs_all[c] + hs_all[256 + c] + hs_all[512 + c] + hs_all[768 + c];
      }
      named_bar(13, NTHR);
      if (sw == 0) {   // exclusive scan of the 256 bucket totals (8 per lane)
        int v[8], sm = 0;
        #pragma unroll
        for (int e = 0; e < 8; e++) { v[e] = hs_all[1024 + 8 * lane + e]; sm += v[e]; }
        int inc = sm;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int o = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += o; }
        int ex = inc - sm;
        #pragma unroll
        for (int e = 0; e < 8; e++) { const int t0 = v[e]; hs_all[1024 + 8 * lane + e] = ex; ex += t0; }
      }
      named_bar(13, NTHR);
      #pragma unroll
      for (int rep = 0; rep < 2; rep++) {
        const int c = st + 128 * rep;
        int base = k0 + hs_all[1024 + c];
        const int c0 = hs_all[c], c1 = hs_all[256 + c], c2 = hs_all[512 + c];
        hs_all[c] = base; base += c0;
        hs_all[256 + c] = base; base += c1;
        hs_all[512 + c] = base; base += c2;
        hs_all[768 + c] = base;
      }
      named_bar(13, NTHR);
      #pragma unroll 8
      for (int kk = k0 + st; kk < ns; kk += NTHR) {
        const int pos = p0_ + kk;
        const int e = pos < maxpos_ ? __ldg(ptab + pos) : 0;
        sbuf_[atomicAdd(&hs[e >> bsh], 1)] = e;
      }
      for (int kk = max(ns, k0) + st; kk < n; kk += NTHR) {   // tail tiles keep their order
        const int pos = p0_ + kk;
        sbuf_[kk] = pos < maxpos_ ? __ldg(ptab + pos) : 0;
      }
      named_arrive(14, 2 * NTHR);   // the compute warps sync on it before their first sorted tile
      return;
    }
  }
  auto csync = [&]() { if constexpr (HS) named_bar(15, NTHR); else __syncthreads(); };
  if (p.K > 1 && tid == 32 && q == 0) {   // the group's accumulators and counters into L2""")
# compute warps: no in-kernel sort / bulk page-table load in HS mode
krep("""  const bool srt = (L == 1) && p.window == 0 && p.sortn > 0;""",
     """  const bool srt = (L == 1) && p.window == 0 && p.sortn > 0 && !HS;""")
krep("""  cp_wait<1>();
  __syncthreads();
  if (p.rope) {""", """  cp_wait<1>();
  csync();
  if (p.rope) {""")
krep("""  cp_wait<0>();
  __syncthreads();
  if (ptbulk) {""", """  cp_wait<0>();
  csync();
  if (ptbulk) {""")
krep("""  __syncthreads();
  if (has_new) patch_new();""", """  csync();
  if (has_new) patch_new();""")
krep("""    cp_wait<STAGES - 2>();
    __syncthreads();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled
    issue_gather(it + STAGES - 1, true);
    if (srt) fill_idx(it + 2 * STAGES - 1);
    else issue_idx(it + 2 * STAGES - 1);""", """    cp_wait<STAGES - 2>();
    csync();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled
    issue_gather(it + STAGES - 1, true);
    if (srt) fill_idx(it + 2 * STAGES - 1);
    else if (HS && it + 2 * STAGES - 1 >= HSU) {   // sorted tiles: entries from the sorter warps
      if (it + 2 * STAGES - 1 == HSU && HSU < ntiles) named_bar(14, 2 * NTHR);
      fill_idx(it + 2 * STAGES - 1);
    } else issue_idx(it + 2 * STAGES - 1);""")
krep("""  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);
  __syncthreads();""", """  if (p.K == 1) return;
  csync();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);
  csync();""")
s = s[:a] + k + s[z:]
# host: the HS instance for the 3-stage sorted mode with page 1
rep("""  auto kern = l1st == 3 ? (tcm ? attn_kernel<1, 3, true> : attn_kernel<1, 3, false>) : (tcm ? attn_kernel<1, STAGES, true> : attn_kernel<1, STAGES, false>);""",
    """  auto kern = l1st == 3 ? (tcm ? attn_kernel<1, 3, true> : attn_kernel<1, 3, false>) : (tcm ? attn_kernel<1, STAGES, true> : attn_kernel<1, STAGES, false>);
  if (l1st == 3 && p.sortn > 0 && page_shift == 0 && (pt_prefetch & 67108864)) {   // hidden sort (bit 26)
    kern = tcm ? attn_kernel<1, 3, true, false, true> : attn_kernel<1, 3, false, false, true>;
    cfg.blockDim = dim3(2 * NTHR, 1, 1);
  }""")
rep("""                  | (8388608 if (length == 1 and not cfg["window"] and SORT_L1) else 0)""",
    """                  | (8388608 if (length == 1 and not cfg["window"] and SORT_L1) else 0)
                  | (67108864 if (length == 1 and not cfg["window"] and SORT_L1 and HIDDEN_SORT) else 0)""")
rep("""SORT_L1 = True          # q_len 1 full attention: gather the CTA's keys in page-bucket order""",
    """SORT_L1 = True          # q_len 1 full attention: gather the CTA's keys in page-bucket order
HIDDEN_SORT = True      # ... sorted by 4 extra sorter warps while the first HSU tiles stream in position order""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
