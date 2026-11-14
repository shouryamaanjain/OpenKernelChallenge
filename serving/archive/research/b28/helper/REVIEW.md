# Review: d2_pack_in_blocks.diff (route-row token packing released per block)

File reviewed: tmp-d2/python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh (line numbers below).
R = verified by reading, I = inferred. No correctness bug found.

## 0. Note on the base tree
wt-b's working-tree nvfp4_experts.cuh is byte-identical to tmp-d2's (diff = 0 lines, both have 4 C_XBLK hits;
wt-b mtime 21:59, tmp-d2 19:15; git shows `AM`). If an A/B timing run takes "base" from the wt-b working tree,
it is timing d2 against d2. Take the base from the wt-b index (`git show :path`) instead. (R)

## 1. Perf risks (most severe first)
- Helper release fences (I). `red.release.gpu` per block (992) drains the warp's outstanding stores before the add.
  The old code had 1 fence per CTA. Now there are min(rounds, 32) per CTA, and per_block = 1 whenever rounds <= 32
  (total <= 32*32*G items, i.e. <= 2112 W rows at G = 132). So small and mid launches pay a fence every round.
  Packing is latency-bound (one 8x16 B load batch per lane per round, `unroll 1`), so the last block can finish
  noticeably later than the old single C_XPREP. That delays the last W experts' first W13 units. To check, measure
  helper packing end time old vs new, or set a floor of 2 rounds per block.
- Loader, per W13 stage 0 (I, small): a linear `S.order` search (896-898, up to nwe dependent smem loads) plus about 4
  runtime divisions (900, 141-143), on the token-tile issue path. Could be done in get_item (producer) or stored in Desc.
- Polls: at most 32 extra acquire + fence.proxy per CTA, and only when blk > xready_blk (901). That is cheap when
  the block is already complete (one L2 round trip). (R/I)

## 2. Questions
Q1 clearing / overlap (R). Line 2011: at launch start, CTA G-1 zeroes the whole other set (CSET = 128 words). That
includes relative [16,48). The current set was zeroed by the previous non-empty launch, and launch n-2 (the last
writer of this set) finished before that launch began (stream order). There is no PDL: moe_kernel is launched without
enable_pdl (launch.cuh 183, 251). An empty launch returns at 1892 before reading C_GEN (1897), clearing (2011) or
incrementing (2086), so the protocol does not see it. These are all the ctrl accesses: 826, 903, 911, 992, 1008, 1023,
1024, 1079, 1217, 1666, 1670, 1897, 2011, 2086. Other builds never write relative [16,48), and each of their launches
clears it in the other set. Words are disjoint: C_XPREP 2, C_DQ 4-5, C_DQS 8+ (defined but never used), C_XBLK
16-47, C_CNT1 64-95, C_CNT2 96-127 (relative, absolute base 256/384). C_PREVN is absolute 16-17 (1023) and C_GEN
is absolute 512. The two 16s are only a coincidence. The scheme assumes the same G for all builds: num_blocks is one
per-device scratch value (py 99) (R). It also assumes one stream.

Q2 mapping (R). Packer item = xpre[o] + 64 t + j (940-942). Its pass is ps = ceil((t+1)P/cnt) - 1 (945), the
inverse of get_item's floor split col0 = ps cnt/P, ncols = (ps+1)cnt/P - col0 (711-712). So the loader's
last = xpre[o] + 64(col0+ncols) - 1 (899) is the pass's maximum item (token end-1, chunk 63). Round and CTA
assignment are identical in old and new (i = (k G + b) 32 + lane), and block = round / per_block on both sides,
with the same total and G. W units always have ncols >= 1 (cnt >= 9 >= P), so last >= 63. Passes that straddle
blocks are safe because each CTA releases blocks in increasing k after packing all earlier rounds. So counter[b] == G
implies every block <= b is fully packed. xpre is strictly increasing on W experts (>= 576 items each), so wfind is
exact.

Q3 ordering (R). Lane stores -> __syncwarp -> lane-0 red.release.gpu. Then ld.acquire.gpu -> fence.proxy.async.global
-> TMA, all by lane 0 (903-907, 922-929). This is the same pattern as the old C_XPREP. The skip path is covered by the
earlier acquire and fence on the same thread, and blk <= xready_blk means that block is complete. Stages > 0 follow
stage 0 in FIFO order on the same thread. Different passes write disjoint regions: dst stays inside
wqoff + ps*NV*8192, at most NV*8192-16. Padding rows nn >= ncols are never written in a launch. They are stale from
earlier launches, as before.

Q4 (R). All CTAs run the same `rounds` and release every block 0..(rounds-1)/per_block exactly once, including CTAs
with no items. nwe == 0 means no packing and no W13 units. total > 0 whenever nwe > 0, so the per_block 0 case is
unreachable. blk <= (R-1)/ceil(R/32) <= 31. Max total is 8192*64 items, so R = 125, per_block = 4, blk <= 31.

Q5 liveness (R/I). The release condition (HAS_W_PATH && nwe > 0) is uniform across CTAs. The helper depends only on
bar 3, which consumers arrive at before consuming (2077). No CTA can exit before its helper finishes (2084). As
before, the scheme needs all G CTAs co-resident.

Q6 (R). With ROUTE_ROWS false, the new branches are dead (constexpr). prepack_x is unchanged apart from the
forceinline pack_item, which uses no lane/base/nw/total. C_XBLK words are untouched (only cleared).

## 3. Other timing dependence (pre-existing, I)
C_GEN wraps after 2^32/G launches. G = 132 keeps alternating across the wrap (floor goes 32537631 -> 0). G = 135
would not: floor goes 31814572 -> 0, both even, so the same set is used twice, counters are stale, and W13 TMA can
pass early. The A-pool claims (C_DQ) depend on timing, but results do not (each unit writes distinct outputs).
