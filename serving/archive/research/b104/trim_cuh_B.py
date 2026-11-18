#!/usr/bin/env python3
"""Condense kernel comment blocks of a PL9x tree, set B (comments only; prove with rig/bench/proj_comment_check.py).
    trim_cuh_B.py TREE"""
import sys

CSRC = "python/sglang/kernels/jit/csrc/muse_spark"
VA = f"{CSRC}/verify_attention.cuh"
RT = f"{CSRC}/nvfp4_experts_routes.cuh"
EL = f"{CSRC}/expert_lending.cuh"
LA = f"{CSRC}/nvfp4_experts_launch.cuh"
PT = f"{CSRC}/nvfp4_experts_ptx.cuh"
TRIMS = [
    # ---- verify_attention.cuh
    (VA,
     """// Speculative-verify attention of one Muse Spark attention-TP rank, fused QKV to output projection (see
// muse_spark_verify_attention.py): 8 query tokens a request, 8 query heads a KV head, head dim 64, FP8 E4M3 paged
// KV cache (page size 1, unit scales). Query and new cache rows are bit-identical to the stock chain; the output
// matches FA3's up to f32 sum order (P = ex2(S*cs + (8 - m)) in f32, unrounded row sum, e4m3 P for P.V). Key splits
// come from cache_seqlens on the device: a launch plan does not depend on sequence lengths.""",
     """// Muse Spark speculative-verify attention of one attention-TP rank (muse_spark_verify_attention.py), FP8 E4M3 KV cache
// (page size 1, unit scales). Query and new cache rows bit-identical to the stock chain; output = FA3's up to f32 sum
// order (f32 P = ex2(S*cs + 8 - m), unrounded row sum, e4m3 P for P.V). Plans do not depend on sequence lengths."""),
    (VA,
     """namespace sglang {
// Internal linkage: the kernels and their tables stay private to this module.
""",
     """namespace sglang {
"""),
    (VA,
     "// [B, pt_stride] int32: cache row of each position (page size 1)",
     "// [B, pt_stride] int32: cache row of each position"),
    (VA,
     "// [max_pos, 64] f32: cos (32) | sin (32); read on RoPE layers only",
     "// [max_pos, 64] f32: cos (32) | sin (32); RoPE layers"),
    (VA,
     "// [B, ngrp, K, 128, PSTR] f32 workspace (K > 1), zero between calls",
     "// [B, ngrp, K, 128, PSTR] f32 (K > 1), zero between calls"),
    (VA,
     "// [B, ngrp, C] int32 workspace (K > 1), zero between calls",
     "// [B, ngrp, C] int32 (K > 1), zero between calls"),
    (VA,
     "// Shared-memory layout (bytes), the same on host and device.",
     "// Shared-memory byte offsets."),
    (VA,
     """  return y;
}

// ---- PTX helpers
""",
     """  return y;
}

"""),
    (VA,
     "// S (+)= Q.K^T: m64n64k32, e4m3 x e4m3 -> f32, both operands from shared memory",
     "// S (+)= Q.K^T"),
    (VA,
     "// O += P.V: m64n64k32, P (e4m3) from registers, V^T (e4m3) from shared memory, f32 accumulate",
     "// O += P.V"),
    (VA,
     """      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// ---- merges and output
""",
     """      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

"""),
    (VA,
     "// rows: n partials [stride] of (o[64], m, l), unnormalized o; merged with weights 2^(m - M)",
     "// n partials (o[64] unnormalized, m, l), stride apart; weights 2^(m - M)"),
    (VA,
     "// One output row (token, query head), 16 threads x 4 dims: FA3's epilogue at v_scale 1, then the output norm-gate.",
     "// FA3's epilogue (v_scale 1) + output norm-gate, one row: 16 threads x 4 dims"),
    (VA,
     """  *reinterpret_cast<uint2*>(p.out + tok * p.Hq * 64 + qh * 64 + 4 * d4) = ov;
}

// ---- prologue (shared by both kernels)
""",
     """  *reinterpret_cast<uint2*>(p.out + tok * p.Hq * 64 + qh * 64 + 4 * d4) = ov;
}

"""),
    (VA,
     """// Bit-identical f32 sum of squares of the Triton _qk_rms_norm_fwd_kernel (4 warps), replaying its add tree for
// BLOCK_M 4 (32 lanes x 2 columns per row) or 8 (16 lanes x 4 columns); lane u holds columns 8u..8u+7.""",
     """// f32 sum of squares bit-identical to Triton _qk_rms_norm_fwd_kernel (4 warps, BLOCK_M 4 / 8: 32 / 16 lanes a row);
// lane u: columns 8u..8u+7"""),
    (VA,
     """// The stock chain's rounding points for one q / k row segment (8 columns per lane): norm -> bf16 -> [interleaved
// RoPE with the Triton kernel's fma contraction -> bf16]. cs4: the 4 (cos, sin) pairs of this lane's columns.""",
     "// Stock-chain rounding, a lane's 8 q / k columns: norm -> bf16 -> [interleaved RoPE, Triton fma -> bf16]"),
    (VA,
     "// All threads: stage the block's q, k, v rows, the new tokens' cache rows and positions, and this CTA's gate rows.",
     "// All threads: stage q, k, v, gate rows, new tokens' cache rows, positions."),
    (VA,
     """// Consumer threads: Q8 gets the 128 e4m3 query rows (64B-swizzled, per KV head); newkv the block's 16 K and 16 V
// e4m3 rows if this CTA attends to them, which the CTA whose range ends at the block's last key writes to the cache.""",
     "// Consumers: Q8 = e4m3 queries (64B swizzle, per KV head), newkv = new K / V e4m3; the writer caches them."),
    (VA,
     """// This CTA's key range [p0, p1) of request b (s cached keys + the block's 8): sliding layers split the window over the
// K*C CTAs (the last one also takes the new keys); full layers split all s + 8 keys in whole tiles.""",
     "// Part q of K*C: keys [p0, p1) of s cached + 8 new; full layers split all keys, sliding the window (last adds new)."),
    (VA,
     "// online softmax of tile it (rows g: hf 0, g + 8: hf 1)",
     "// online softmax (hf 0: row g, hf 1: row g + 8)"),
    (VA,
     "// ---- push f32 partial rows (o, m, l) to their owner CTA: row (token 2*warp + hf, head h*8 + g)",
     "// ---- push (o, m, l) to owner CTAs: token 2*warp + hf, head h*8 + g"),
    (VA,
     "// ---- merge this CTA's rows over the cluster; K > 1: then across the request's clusters",
     "// ---- merge owned rows: cluster, then (K > 1) all clusters"),
    (VA,
     "// [72][128] f32: consumer 1's partials (after the main loop)",
     "// [72][128] f32 partials of consumer 1 (after the loop)"),
    (VA,
     "// ---- merge the two consumer warpgroups' partials in f32 (K ring is free: every gathered tile was consumed)",
     "// ---- merge both consumers' partials (K ring free: all tiles consumed)"),
    (VA,
     """// One 16-CTA cluster per (request, KV head, query half: 4 tokens, 32 query rows); each CTA takes 128 window keys,
// the last one also the block's 8 new keys. e4m3 converts exactly to f16 for mma.sync; all merges are in f32.""",
     "// 16-CTA cluster per (request, KV head, 4-token query half); CTA: 128 window keys (last: + 8 new). e4m3 -> f16 exact."),
    (VA,
     "// K16 / V16 rows: 128 window keys + 8 new keys + 8 zero rows",
     "// K16 / V16 rows: 128 window + 8 new + 8 zero"),
    (VA,
     "// Two P = ex2(S * cs + n) in f32 (n = 8 - m*cs, FA3's form): unrounded into the row sum, then e4m3 (as FA3) -> f16.",
     "// Two P (FA3's form): unrounded into l, e4m3 -> f16."),
    (VA,
     "// queries: the stock FP8 E4M3 query, converted exactly to f16",
     "// queries: stock FP8 E4M3 query as f16"),
    (VA,
     "// The block's new keys / values: stock rounding -> e4m3 -> cache (th 0) and f16 rows 128..135.",
     "// New K / V: stock rounding -> e4m3 -> cache (th 0), f16 rows 128..135."),
    (VA,
     "// S = Q.K^T (raw units), this warp's 16 rows x 32 keys (+ 8 new); two accumulators per n-tile (dims 0-31, 32-63)",
     "// S = Q.K^T (raw units): a warp's 16 rows x 32 keys (+ 8 new)"),
    (VA,
     "// merge the 4 key quarters of each row group in f32 (warps kq 0 / 1 take dims 0-31 / 32-63), push to owners",
     "// merge 4 key quarters, push to owners (kq 0 / 1: dims 0-31 / 32-63)"),
    (VA,
     "// this thread's 8 dims of rows A (g) and B (g + 8), unnormalized",
     "// rows A (g), B (g + 8): 8 dims, unnormalized"),
    (VA,
     "// owner: rows R = 2 * rank + lr merged over the 16 CTAs, then the output norm + gate",
     "// owner: rows 2 * rank + lr over 16 CTAs, then output norm + gate"),
    (VA,
     """// Once per process: the largest shared-memory layout (one CTA per cluster) and the right to launch clusters of
// 12 and 16 CTAs, which are not portable sizes; the plan only uses sizes the device reports as launchable.""",
     "// Once per process: largest smem layout, non-portable clusters (12, 16); the plan checks launchability."),
    (VA,
     """/// \\brief Clusters of `cluster_size` CTAs of kernel 0 attn8, 1 attn8w or 2 lean8s that fit on the device at once;
/// 0 when the device cannot launch such a cluster.""",
     "/// \\brief Co-resident `cluster_size`-CTA clusters of `kernel` (0 attn8, 1 attn8w, 2 lean8s); 0 if none."),
    (VA,
     """/// Tensors as in muse_spark_verify_attention (Python); `cos_sin` [max_position, 64] fp32, cos half then sin half;
/// `page_table` read below `cache_seqlens - 8`; workspaces `gpart` and `counter` zero at first use. kernel: 0 attn8,
/// 1 attn8w, 2 lean8s; num_clusters per request and KV head pair; norm_lanes: lanes per row of the replaced op's
/// QK-norm reduction (it fixes the fp32 sum order).""",
     """/// Tensors as in muse_spark_verify_attention (Python); `page_table` read below `cache_seqlens - 8`; `gpart`, `counter`
/// zero at first use. kernel: as above; num_clusters per (request, KV head pair); norm_lanes: lanes per row of the
/// replaced QK-norm (fixes the f32 sum order)."""),
    (VA,
     "// attn8w has no sliding-window or RoPE path.",
     "// attn8w has no RoPE path."),
    (VA,
     "// merge_global takes at most 16 clusters per request.",
     "// merge_global: <= 16 clusters."),
    # ---- nvfp4_experts_routes.cuh
    (RT,
     "// The route-row layout kernels: one local route per row, launches of whole tokens, a launch's rows grouped by expert.",
     "// Route-row layout: a row per local route, whole tokens per launch."),
    (RT,
     """// A token's routes stay in one launch: the next token opens a new launch once this many rows are laid out, so a
// launch holds at most LAUNCH_FILL_ROWS - 1 + TOPK = MAXM rows.""",
     "// A token never straddles launches: the next opens a new launch at this many rows (<= MAXM a launch)."),
    (RT,
     "// Tokens per block of the per-token layout kernels, one per thread; arbitrary.",
     "// Tokens (threads) a block; arbitrary."),
    (RT,
     "// The route-row layout of one call, in one int32 scratch buffer.",
     "// A call's route-row layout (one int32 scratch)."),
    (RT,
     "// [launches * MAXM] global expert id of each row, -1 on unused rows",
     "// [launches * MAXM] global expert id, -1 if unused"),
    (RT,
     "// [tokens * TOPK] the rows of a token's local routes within its launch, slot order, then -1",
     "// [tokens * TOPK] launch rows of a token's local routes (slot order), then -1"),
    (RT,
     "// [launches + 1] first token of each launch; num_tokens past the last token",
     "// [launches + 1] first token; num_tokens past the last"),
    (RT,
     "// [launches * NEXP] the launch's first row of the expert, less its routes in earlier launches",
     "// [launches * NEXP] expert's first row less its earlier-launch routes"),
    (RT,
     "// [chunks * NEXP] routes of each expert in the chunk, then in the chunks before it",
     "// [chunks * NEXP] routes per expert in the chunk, then before it"),
    (RT,
     "// [chunks] local routes in the chunks before it",
     "// [chunks] local routes in earlier chunks"),
    (RT,
     "// enough for every slot being local",
     "// enough if every slot is local"),
    (RT,
     """// The layout of a call's local routes, one row each, by five kernels. Packed in (token, slot) order, token t starts at
// start[t] and belongs to launch start[t] / LAUNCH_FILL_ROWS; in its launch a route's row is its expert's first row
// plus that expert's routes in the launch's earlier tokens (a stable sort by expert). A token's ids are distinct.""",
     """// Five kernels: token t (routes from start[t], (token, slot) order) is in launch start[t] / LAUNCH_FILL_ROWS; a route's
// row there = its expert's first row + the expert's routes in earlier tokens (stable sort). A token's ids are distinct."""),
    (RT,
     """// Runs first (one block per chunk, one thread per token): inside the chunk, every token's start (left in
// token_launch) and every local route's count of earlier routes to its expert (left in token_rows); the chunk's
// routes per expert; every row marked unused.""",
     "// 1/5 (block per chunk), chunk-local: token starts (token_launch), expert ranks (token_rows), chunk_expert; row_ids -1."),
    (RT,
     "// per warp and expert: the lanes whose token routes to it",
     "// per warp and expert: lanes whose token routes to it"),
    (RT,
     """    table.row_ids[r] = -1;
  int local[TOPK];  // all of a token's ids in flight together""",
     """    table.row_ids[r] = -1;
  int local[TOPK];"""),
    (RT,
     """// Runs second (one warp, lane e): chunk_expert and chunk_start go from a chunk's own routes to those of the
// chunks before it; no launch has a first token or a row yet.""",
     "// 2/5 (one warp, lane e): chunk_expert, chunk_start := earlier chunks' routes; clears launches."),
    (RT,
     "// chunks whose loads are in flight together",
     "// chunks loaded together"),
    (RT,
     """// Runs third (one block per chunk, one thread per token): every token's launch and the launches' first tokens;
// token_rows goes to the count of earlier routes in the whole call; the chunk's routes per expert are added to
// the launches' rows, once per chunk and launch.""",
     "// 3/5 (block per chunk): token launches, launch first tokens; token_rows call-wide; chunk routes into launch_counts."),
    (RT,
     """    route_starts_kernel(const int* __restrict__ ids, int num_tokens, int local_start, RouteTable table) {
  __shared__ unsigned routed[CHUNK_TOKENS / 32][NEXP];  // as in route_counts_kernel""",
     """    route_starts_kernel(const int* __restrict__ ids, int num_tokens, int local_start, RouteTable table) {
  __shared__ unsigned routed[CHUNK_TOKENS / 32][NEXP];"""),
    (RT,
     "// The token before a launch's first one starts below the launch and has at most TOPK routes.",
     "// The token before a launch's first starts below it with <= TOPK routes."),
    (RT,
     "// Runs fourth (one warp, lane e): each expert's first row in every launch.",
     "// 4/5 (one warp, lane e): expert_first."),
    (RT,
     "  int before = 0;  // the expert's routes in earlier launches",
     "  int before = 0;"),
    (RT,
     "// Runs last (any grid): the rows, and every token's row list.",
     "// 5/5 (any grid): the rows and token_rows."),
    # ---- expert_lending.cuh
    (EL,
     "// Route bookkeeping of per-pass expert lending (srt/layers/muse_spark/muse_spark_expert_lending.py).",
     "// Per-pass expert lending bookkeeping (srt/layers/muse_spark/muse_spark_expert_lending.py)."),
    (EL,
     "// Mirrored in kernels/ops/moe/muse_spark_expert_lending.py.",
     "// Mirrored in ops/moe/muse_spark_expert_lending.py."),
    (EL,
     """// Experts a rank lends / borrows in a pass at most (the mask and pack kernels' loan lists). Not swept; on recorded
// routing plans within them leave the busiest rank 4% above the mean. Mirrored in ops/moe/muse_spark_expert_lending.py.""",
     "// Loan list sizes (experts lent / borrowed a pass); not swept. Mirrored in ops/moe/muse_spark_expert_lending.py."),
    (EL,
     """/// \\brief (expert, split) pairs of a rank's loans: rows with row % kSplitUnits below `split` move their route to
/// `expert`. An unused pair holds an id no route has.""",
     "/// \\brief A rank's loans: routes to `expert` of rows with row % kSplitUnits < `split` move; unused: no route's id."),
    (EL,
     "// One row per thread; the block size is arbitrary.",
     "// One row per thread; arbitrary."),
    (EL,
     "// Grid-stride and memory-bound; arbitrary.",
     "// Grid-stride, memory-bound; arbitrary."),
    (EL,
     "/// \\brief Slot of the route of `row` that the borrower of `expert` takes over, or -1.",
     "/// \\brief Slot of `row`'s route the borrower of `expert` takes over, or -1."),
    (EL,
     "/// \\brief One packed slot with no route yet: every column not local, zero weights.",
     "/// \\brief Empty packed slot: no column local, zero weights."),
    (EL,
     "/// \\brief Counts a pass's routes per expert and row unit (row % kSplitUnits); ids outside [0, num_experts) are skipped.",
     "/// \\brief Routes per expert and row unit (row % kSplitUnits); other ids skipped."),
    (EL,
     "/// \\brief out = ids with the routes a donor lent away marked not local; out may not alias ids.",
     "/// \\brief out = ids with lent-away routes not local; out must not alias ids."),
    (EL,
     """/// \\brief Counts, per block, the rows with a route a borrower takes over. Thread i of block b looks at row
/// b * blockDim.x + i; `muse_spark_borrowed_rows_pack_kernel` runs on the same grid and turns the counts into offsets.""",
     "/// \\brief Per-block counts of borrower-taken rows, a row a thread; the pack kernel (same grid, rows) makes offsets."),
    (EL,
     """/// \\brief Packs the rows with a route a borrower takes over, one slot per row, in row order (as pack_borrowed_rows);
/// every slot is written by exactly one thread, the slots past the last taken row shared out over all threads.""",
     "/// \\brief Packs rows with a borrowed route, a slot each in row order (as pack_borrowed_rows); one writer a slot."),
    (EL,
     "// Taken rows of each warp of this block, then of the blocks before this one and of all blocks.",
     "// Taken rows: per warp, in earlier blocks, in all blocks."),
    (EL,
     "// A slot past the last taken row adds zeros; each names a different row, so the adds do not pile up on one.",
     "// Padding slots add zeros, each to a different row."),
    (EL,
     "/// \\brief Loans from the flat list the Python op passes: (expert, split) pairs, already padded to kPairs.",
     "/// \\brief Loans from the op's flat (expert, split) list, padded to kPairs."),
    (EL,
     "/// \\brief Launches `muse_spark_route_histogram_kernel`; `histogram` must be zero on entry.",
     "/// \\brief Launches the histogram kernel; `histogram` zero on entry."),
    (EL,
     """  TensorMatcher({num_experts, kSplitUnits}).with_dtype<int32_t>().with_device(device).verify(histogram);
  const int64_t rows = num_rows.unwrap();
  if (rows == 0) return;
  // At most 1024 blocks; the kernel strides over the grid.
""",
     """  TensorMatcher({num_experts, kSplitUnits}).with_dtype<int32_t>().with_device(device).verify(histogram);
  const int64_t rows = num_rows.unwrap();
  if (rows == 0) return;
"""),
    (EL,
     "/// \\brief Launches `muse_spark_lent_routes_mask_kernel`; `lent` holds kMaxLent (expert, split) pairs, flat.",
     "/// \\brief Launches the mask kernel; `lent`: kMaxLent flat (expert, split) pairs."),
    (EL,
     """  TensorMatcher({num_rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids).verify(out);
  const int64_t rows = num_rows.unwrap();
  if (rows == 0) return;
  // At most 1024 blocks; the kernel strides over the grid.
""",
     """  TensorMatcher({num_rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids).verify(out);
  const int64_t rows = num_rows.unwrap();
  if (rows == 0) return;
"""),
    (EL,
     "/// \\brief Launches the borrowed-rows count and pack kernels; `borrowed` holds kMaxBorrowed (expert, split) pairs, flat.",
     "/// \\brief Launches the count and pack kernels; `borrowed`: kMaxBorrowed flat (expert, split) pairs."),
    (EL,
     "// At least one block, which then only writes the slots no row fills.",
     "// >= 1 block: padding slots when no rows."),
    (EL,
     "// Read by the second launch; later allocations on this stream are ordered after it.",
     "// Read by the 2nd launch; later allocations on the stream are ordered after it."),
    # ---- nvfp4_experts_launch.cuh
    (LA,
     "// Host entry points of the routed NVFP4 expert kernel (nvfp4_experts.cuh).",
     "// Host entry points of nvfp4_experts.cuh."),
    (LA,
     "// [rows, 512, 32, 1152] uint8 packed gate/up weights",
     "// [rows, 512, 32, 1152] uint8 gate/up"),
    (LA,
     "// [rows, 256, 32, 1152] uint8 packed down weights",
     "// [rows, 256, 32, 1152] uint8 down"),
    (LA,
     "// The weights and the per-device scratch every entry point takes.",
     "// Weights and per-device scratch."),
    (LA,
     "// The banks: the 32 local experts, then up to RMAX replica rows (copies of other ranks' experts).",
     "// Banks: 32 local experts, then <= RMAX replica rows (other ranks' experts)."),
    (LA,
     "// [rows] fp32, 128 x the BF16 global scale of the gate/up weights",
     "// [rows] fp32, 128 x gate/up BF16 global scale"),
    (LA,
     "// [rows] fp32, 128 x the BF16 global scale of the down weights",
     "// [rows] fp32, 128 x down BF16 global scale"),
    (LA,
     "// uint8 scratch for the packed operand tiles",
     "// uint8 operand tile scratch"),
    (LA,
     "// Checks the operands and fills what every launch of a call shares; maps: [4] tensor maps (two banks x normal, wide).",
     "// Checks operands, fills what a call's launches share; maps: [4] (2 banks x normal / wide)."),
    (LA,
     "// A bank of fewer rows than slots serves calls that route to its rows only (borrowed experts).",
     "// A bank of fewer rows (borrowed experts) serves only calls routed to its rows."),
    (LA,
     "// Not behind a static: a function-local static here is one object for every build in the process.",
     "// Not static: a function-local static is one object for all builds in the process."),
    (LA,
     """// [m-tile row][granule][1152 B] views of the two weight banks (8-byte elements); a box is one granule of a W
  // unit's m-tile rows: 16 (maps 0, 1) or, for wide units, 8 (maps 2, 3).""",
     "// Views [m-tile row][granule][1152 B] of the banks (8-byte elements); box: a granule x WMT (WMT_WIDE) rows."),
    (LA,
     """/// \\brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts, for calls of several
/// launches: a launch is filled with local routes (one row each), not with tokens. Operands as in the Python op and
/// ExpertOperands; route_table: int32 scratch of RouteTable::ints(T); num_blocks: the device's SM count.""",
     """/// \\brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts, launches filled by routes (a row
/// each), not tokens. route_table: int32 [RouteTable::ints(T)] scratch; num_blocks: SM count."""),
    (LA,
     """/// \\brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts (operands as in the Python op
/// and ExpertOperands; num_blocks: the device's SM count); calls larger than this build takes use the route-row build.""",
     "/// \\brief The route-row entry's sum in one launch (num_blocks: SM count); larger calls use the route-row build."),
    (LA,
     "// One launch: the route lists live in shared memory (MAXM tokens), and the A-only builds hold fewer.",
     "// One launch: route lists in shared memory (MAXM tokens; fewer in A-only builds)."),
    # ---- nvfp4_experts_ptx.cuh
    (PT,
     "// PTX and numeric primitives of the routed NVFP4 expert kernel.",
     "// PTX and numeric helpers of nvfp4_experts.cuh."),
    (PT,
     """// relaxed arrive without a fence: every handoff through these barriers is shared-memory data (or a release of
// shared-memory reads); global-memory handoffs use their own release/acquire or sentinel checks""",
     "// relaxed, no fence: shared-memory handoffs only (data or reads done); global ones use release/acquire or sentinels"),
    (PT,
     "// arrive from lane 0 only, as a predicated instruction (no divergent branch inside wgmma pipelines)",
     "// lane 0, predicated (no divergent branch in wgmma pipelines)"),
    (PT,
     "// support warps: wait with a suspend-time hint, so a waiting thread sleeps instead of taking the consumers' issue slots",
     "// suspend-time hint (support warps)"),
    (PT,
     "// weights are read once per call: evict-first keeps activations, token tiles and intermediates in L2",
     "// weights: read once per call"),
    (PT,
     """// through L1 (.ca): another warp's later loads of these sectors hit L1 (measured: ~430 vs ~2900 cycles under the
// weight stream); .cg (above) bypasses L1""",
     "// .ca: through L1 (other warps reload these sectors); .cg bypasses L1"),
    (PT,
     "// wgmma m64nNk16, f32 += bf16 (A: 4 registers per thread) x bf16 (B: shared memory); N / 2 accumulators per thread.",
     "// m64nNk16 bf16, A in registers; N / 2 f32 accumulators a thread"),
    (PT,
     """// B tile descriptor: K-major, no swizzle, core matrices of 8 tokens x 16 B; LBO (K halves) 128 B, SBO (8-token groups)
// 256 B""",
     "// B descriptor: K-major, no swizzle, 8-token x 16 B core matrices; LBO: K halves, SBO: 8-token groups"),
    (PT,
     """// E5M3 scale byte (sf * 2^7) -> bf16x2 of sf * 2^119 in both halves (with the 2^126 code bias,
// code * scale = value * 2^-7)""",
     "// E5M3 scale byte (sf * 2^7) -> bf16x2 of sf * 2^119, both halves (2^126 code bias: code * scale = value * 2^-7)"),
    (PT,
     "// inter / zbuf rows hold 0xFFFF (a bf16 NaN no computation here produces) until written; readers poll.",
     "// inter / zbuf rows hold 0xFFFF (a NaN never produced here) until written; readers poll."),
    (PT,
     "// fp32 -> BF16 (round to nearest even) -> fp32: the rounding points of the stock GEMM write-out",
     "// stock GEMM write-out rounding (BF16 RNE)"),
    (PT,
     """// One lane's 8 codes of a k-step -> the 4 A registers (rows g, g+8, g, g+8), scaled, in 8 integer ops: a1 / a2's
// codes sit rotated by 10 / 13, and one multiply spreads a3's into place (three disjoint shifted copies, no carries).""",
     "// 8 codes of a k-step -> 4 scaled A registers (rows g, g+8, g, g+8); a3's via one carry-free multiply"),
    (PT,
     """// Both rows' scales of a k-step group in one bf16x2 (row g low, g + 8 high), broadcast by HMUL2 operand selectors;
// k16 = 16 is kept opaque so the multiply stays an IMAD (FMA pipe), not a shift + add on the ALU pipe.""",
     "// Both rows' scales of a k-step group in one bf16x2 (g low, g + 8 high); k16 opaque to keep an IMAD (FMA pipe)"),
]


def main():
    tree = sys.argv[1].rstrip("/")
    saved = 0
    for rel, old, new in TRIMS:
        path = f"{tree}/{rel}"
        text = open(path).read()
        if text.count(new) == 1 and old not in text:
            continue
        assert text.count(old) == 1, (rel, old[:50], text.count(old))
        assert all(len(x) <= 120 for x in new.split("\n")), (rel, new[:50])
        open(path, "w").write(text.replace(old, new))
        saved += len(old) - len(new)
    print(f"saved {saved} B")


if __name__ == "__main__":
    main()
