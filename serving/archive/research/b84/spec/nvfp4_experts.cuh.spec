@@ 1-5
// Routed NVFP4 experts of one Muse Spark EP rank as one persistent kernel (see muse_spark_nvfp4_experts.py).
// Every BF16 rounding point of the Marlin chain it replaces is kept: results differ only by fp32 sum order.

@@ 53-55
// Route-row build: one local route per row; launch l's rows [l MAXM, (l + 1) MAXM), grouped by expert (routes header).

@@ 79-82
// W stage: a unit's m-tiles (wmt) x one granule (128 K) of weights, then the token tile (NV x 128 bf16).

@@ 107-108
// Rows per copy of inter / zbuf / prev_routes: one value for every build, as builds restore each other's rows.

@@ 114-115
// Padding rows of a launch's packed W-pass tiles (under 16 per pass); mirrored in the Python op.

@@ 149-150
// W unit cost by token variant (units of CA): measured on H200, tuned so CTAs with W units finish with the others.

@@ 152-155
// 80-128 tokens: WC64 x stage cycles / 1383, cycles measured on H100 (some sizes interpolated); not measured on H200.

@@ 181-182
// Token builds take replicas: A-only builds decide the moves in warp 0 at kernel start, the wide build after all ids.

@@ 307-310
// Replica table p.rep (count, then id | host rank << 8 | bank row << 16): the Python op documents the move rule.

@@ 358-360
// Bytes a W13 unit of nv tokens stages for W2 (m-tiles x 8 features x nv bf16); the tile overlays the partial sums.

@@ 421-423
// This CTA's A range in phase ph, sized so A plus snake-order W cost is about equal on every CTA; sets S.rready[ph].

@@ 518-519
  // <= 8-token build: ascending index (cost is the same at <= 8 columns), derivable from the mask at kernel start

@@ 553-554
  // A-only phase 0: this CTA's first A unit is known now; start its weights before the rest of the schedule is built.

@@ 683-684
    // Dynamic pool (tuned on H200), absorbing the W cost model's imbalance; none once the W units cover the grid

@@ 697-698
        // two expert groups, each split over all CTAs: phase 1 starts on experts whose W13 units ended mid phase 0

@@ 716-717
// Consumer warps 1-7: per-expert pair lists in token order (identical in every CTA), beside warp 0's schedule.

@@ 775-776
// Item k of phase ph: this CTA's A units, then its W units; A-first lets W13 units and the token packing finish.

@@ 862-863
      // descriptor first: the loader's L1 touches of the unit's token rows get that much more lead over its weights

@@ 867-868
      // At most DEPTHF A stages in flight: other fetches queue behind them; DEPTHF x 36 KB must cover DRAM latency.

@@ 877-878
        // multi-pass experts keep evict_normal: the other pass reads the same unit from L2 at about the same time

@@ 924-925
// Loader warp: each W stage's token tile, one TMA from xp or ip into the stage's slot after its weights, same barrier.

@@ 950-951
        // up to LT_MAXR rows, one 16-B .ca chunk per 32-B sector; W2 rows only once their expert's W13 units are done

@@ 1087-1088
  // Sentinel restore: record this call's routing, and reset to 0xFFFF the rows the last call wrote in the other copy

@@ 1103-1104
  // once their W13 counts complete, pull the first phase-1 experts' inter rows into L1 ahead of the first W2 B load

@@ 1183-1184
    // No W13 count poll: the sentinels tell unwritten rows, and a poll would add a round trip behind the weights.

@@ 1281-1284
// W epilogues stay rolled loops: unrolled, each variant's ~9 KB of code is fetched cold behind in-flight weights.

@@ 1290-1291
  // mtl: m-tile within the W2 stage's 16; a wide unit is its first or second 8 (four k-steps), and T holds that half.

@@ 1339-1341
// W unit: 16 m-tiles, full K in 32 granule stages; warp 4 wg + wi takes m-tiles 8 wg + wi and 8 wg + 4 + wi.

@@ 1384-1386
        // 16 tokens: mma.sync (B by ldmatrix), as RS wgmma's ~20 issue cycles per instruction do not overlap the decode

@@ 1470-1471
// Wide W unit: 8 m-tiles, warp w takes m-tile w; k order and arithmetic match run_w, so a route gets the same bits.

@@ 1500-1501
    // k-steps per commit group (H100: 4 is no faster, and releasing the slot before the stage drains is slower)

@@ 1564-1565
  // syncwarp, then a release arrival: a relaxed arrival by lane 0 alone does not order the other lanes' stores

@@ 1593-1594
        // zeroed though load_b fills them first: left undefined, ptxas keeps them live through the W loops, which spill

@@ 1603-1604
          // W13 B fragments (x rows) carry over to an expert with the same tokens; W2 rows (inter) always reload

@@ 1683-1684
// Reducer warp: each A unit's partial sums and epilogue (global stores stay off the consumer warps); counts W units.

@@ 1689-1690
  // n = -2, -1: dry passes (no columns) fetch the epilogue's cold code while the warp waits for its first unit

@@ 1745-1746
// This thread's slice of route r's z row; row: lane r's row (route rows) or the token's first row (token builds).

@@ 1752-1754
// Requests token t's local routes' z slices into stage ([route][2][32 lanes]; the caller commits); returns their mask.

@@ 1786-1787
// Any 0xFFFF halfword in a lane's 32 B of z: (x - 0x00010001) & ~x & 0x80008000 tests for a zero halfword of x = ~w.

@@ 1801-1804
// out[t] = sum over t's local slots of topw * z / rms(z); rolled loops (cold code); route rows prefetch the next token.

@@ 1810-1811
  // post-norm weights stay in registers: per-route shared-memory reads would be 16-way bank conflicted

@@ 1927-1928
// warp 0 at kernel start: the schedule, phase 0's A range when it has W units, and the first weights

@@ 1933-1934
  // phase 0's A range is built here, not on the reducer warp, whose cold code would hold back the first weights

@@ 1938-1939
  // thread 0 starts slot 0's TMA here, before the support warps: the producer's code is still cold

@@ 1992-1993
  // A launch without tokens leaves before the call protocol, so the generation counter does not count it.

@@ 1999-2000
  // control counters: two sets alternating by call (generation = exits / CTAs); each call clears the other for the next

@@ 2062-2063
  // <= 8-token build: the first two phase-0 A units are requested as soon as the ids land (S.early, S.early2)

@@ 2125-2126
  // routing ids -> shared memory, all loads in flight together; counts below take one atomic per expert per 32 ids

@@ 2197-2198
    // While warp 0 builds the schedule: constants to shared memory, and this CTA's share of x to L2 before the weights

@@ 130-131
// control words (zero between calls) within a counter set: C_DQ + ph pool claims, C_CNT1 / C_CNT2 + e finished m-tiles

@@ 134-135
// Route-row launches release the packing per block of rounds (set word C_XBLK + block); a W13 unit waits for its block.

@@ 1009-1010
// One W13 token-tile packing item (token, 64-K chunk): 128 B of x -> 8 rows of 16 B (k-steps 4 jj + s, halves h).
