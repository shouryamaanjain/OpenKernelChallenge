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
     """// Speculative-verify attention of one Muse Spark attention-TP rank, fused QKV to output projection
// (muse_spark_verify_attention.py): 8 query tokens a request, 8 query heads a KV head, head dim 64, FP8 E4M3 KV cache,
// page size 1, unit scales. Query and new cache rows bit-identical to the stock chain; output = FA3's up to f32 sum
// order (f32 P = ex2(S*cs + 8 - m), unrounded row sum, e4m3 P for P.V). Key splits made on the device from
// cache_seqlens: plans do not depend on sequence lengths."""),
    (VA,
     "// Internal linkage: the kernels and their tables stay private to this module.",
     "// Internal linkage: kernels and tables private to this module."),
    (VA,
     "// Shared-memory layout (bytes), the same on host and device.",
     "// Shared-memory byte offsets, same on host and device."),
    (VA,
     "// [B, pt_stride] int32: cache row of each position (page size 1)",
     "// [B, pt_stride] int32: cache row of each position"),
    (VA,
     "// S (+)= Q.K^T: m64n64k32, e4m3 x e4m3 -> f32, both operands from shared memory",
     "// S (+)= Q.K^T, both operands in shared memory"),
    (VA,
     "// O += P.V: m64n64k32, P (e4m3) from registers, V^T (e4m3) from shared memory, f32 accumulate",
     "// O += P.V: P in registers, V^T in shared memory"),
    (VA,
     "// rows: n partials [stride] of (o[64], m, l), unnormalized o; merged with weights 2^(m - M)",
     "// rows: n partials [stride] of (o[64] unnormalized, m, l); weights 2^(m - M)"),
    (VA,
     "// One output row (token, query head), 16 threads x 4 dims: FA3's epilogue at v_scale 1, then the output norm-gate.",
     "// One output row (token, query head), 16 threads x 4 dims: FA3's epilogue (v_scale 1), then output norm-gate."),
    (VA,
     """// ---- prologue (shared by both kernels)
// Bit-identical f32 sum of squares of the Triton _qk_rms_norm_fwd_kernel (4 warps), replaying its add tree for
// BLOCK_M 4 (32 lanes x 2 columns per row) or 8 (16 lanes x 4 columns); lane u holds columns 8u..8u+7.""",
     """// ---- shared prologue
// f32 sum of squares bit-identical to Triton's _qk_rms_norm_fwd_kernel (4 warps): its add tree at BLOCK_M 4 (32 lanes x
// 2 columns a row) or 8 (16 x 4); lane u holds columns 8u..8u+7."""),
    (VA,
     """// The stock chain's rounding points for one q / k row segment (8 columns per lane): norm -> bf16 -> [interleaved
// RoPE with the Triton kernel's fma contraction -> bf16]. cs4: the 4 (cos, sin) pairs of this lane's columns.""",
     """// Stock-chain rounding of a lane's 8 q / k columns: norm -> bf16 -> [interleaved RoPE, Triton's fma contraction ->
// bf16]. cs4: (cos, sin) of the lane's 4 column pairs."""),
    (VA,
     "// All threads: stage the block's q, k, v rows, the new tokens' cache rows and positions, and this CTA's gate rows.",
     "// All threads: stage the block's q, k, v rows, new tokens' cache rows and positions, this CTA's gate rows."),
    (VA,
     """// Consumer threads: Q8 gets the 128 e4m3 query rows (64B-swizzled, per KV head); newkv the block's 16 K and 16 V
// e4m3 rows if this CTA attends to them, which the CTA whose range ends at the block's last key writes to the cache.""",
     """// Consumers: Q8 = 128 e4m3 query rows (64B swizzle, per KV head); newkv = the block's 16 K + 16 V e4m3 rows if this CTA
// attends to them; the CTA whose range ends at the block's last key writes them to the cache."""),
    (VA,
     """// This CTA's key range [p0, p1) of request b (s cached keys + the block's 8): sliding layers split the window over the
// K*C CTAs (the last one also takes the new keys); full layers split all s + 8 keys in whole tiles.""",
     """// This CTA's keys [p0, p1) of request b (s cached + 8 new): sliding layers split the window over the K*C CTAs (the last
// also takes the new keys), full layers all s + 8 keys in whole tiles."""),
    (VA,
     "// ---- push f32 partial rows (o, m, l) to their owner CTA: row (token 2*warp + hf, head h*8 + g)",
     "// ---- push partial rows (o, m, l) to their owner CTAs: row (token 2*warp + hf, head h*8 + g)"),
    (VA,
     "// ---- merge the two consumer warpgroups' partials in f32 (K ring is free: every gathered tile was consumed)",
     "// ---- merge the two consumer warpgroups' partials in f32 (K ring free: all gathered tiles consumed)"),
    (VA,
     """// One 16-CTA cluster per (request, KV head, query half: 4 tokens, 32 query rows); each CTA takes 128 window keys,
// the last one also the block's 8 new keys. e4m3 converts exactly to f16 for mma.sync; all merges are in f32.
constexpr int LV_KS = 144;  // K16 / V16 rows: 128 window keys + 8 new keys + 8 zero rows""",
     """// One 16-CTA cluster per (request, KV head, query half: 4 tokens, 32 rows); a CTA takes 128 window keys, the last also
// the 8 new ones. e4m3 -> f16 is exact (mma.sync operands); merges in f32.
constexpr int LV_KS = 144;  // K16 / V16 rows: 128 window + 8 new keys + 8 zero rows"""),
    (VA,
     "// Two P = ex2(S * cs + n) in f32 (n = 8 - m*cs, FA3's form): unrounded into the row sum, then e4m3 (as FA3) -> f16.",
     "// Two f32 P = ex2(S * cs + n), n = 8 - m*cs, as FA3: unrounded into the row sum, e4m3 for P.V (then f16)."),
    (VA,
     "{  // queries: the stock FP8 E4M3 query, converted exactly to f16",
     "{  // queries: the stock FP8 E4M3 query, exact in f16"),
    (VA,
     "// The block's new keys / values: stock rounding -> e4m3 -> cache (th 0) and f16 rows 128..135.",
     "// New keys / values: stock rounding -> e4m3 -> cache (th 0) and f16 rows 128..135."),
    (VA,
     "{  // merge the 4 key quarters of each row group in f32 (warps kq 0 / 1 take dims 0-31 / 32-63), push to owners",
     "{  // merge each row group's 4 key quarters in f32 (warps kq 0 / 1: dims 0-31 / 32-63), push to owners"),
    (VA,
     "// this thread's 8 dims of rows A (g) and B (g + 8), unnormalized",
     "// 8 dims of rows A (g) and B (g + 8), unnormalized"),
    (VA,
     """// Once per process: the largest shared-memory layout (one CTA per cluster) and the right to launch clusters of
// 12 and 16 CTAs, which are not portable sizes; the plan only uses sizes the device reports as launchable.""",
     """// Once per process: the largest shared-memory layout (cluster size 1) and non-portable cluster sizes (12, 16 CTAs);
// plans use only sizes the device reports launchable."""),
    (VA,
     """/// \\brief Clusters of `cluster_size` CTAs of kernel 0 attn8, 1 attn8w or 2 lean8s that fit on the device at once;
/// 0 when the device cannot launch such a cluster.""",
     "/// \\brief Clusters of `cluster_size` CTAs of `kernel` (0 attn8, 1 attn8w, 2 lean8s) that fit at once; 0 if none can."),
    (VA,
     """/// Tensors as in muse_spark_verify_attention (Python); `cos_sin` [max_position, 64] fp32, cos half then sin half;
/// `page_table` read below `cache_seqlens - 8`; workspaces `gpart` and `counter` zero at first use. kernel: 0 attn8,
/// 1 attn8w, 2 lean8s; num_clusters per request and KV head pair; norm_lanes: lanes per row of the replaced op's
/// QK-norm reduction (it fixes the fp32 sum order).""",
     """/// Tensors as in muse_spark_verify_attention (Python); `cos_sin` [max_position, 64] fp32 (cos | sin); `page_table` read
/// below `cache_seqlens - 8`; `gpart`, `counter` zero at first use. kernel: 0 attn8, 1 attn8w, 2 lean8s; num_clusters
/// per request and KV head pair; norm_lanes: lanes per row of the replaced QK-norm reduction (sets the f32 sum order)."""),
    # ---- nvfp4_experts_routes.cuh
    (RT,
     "// The route-row layout kernels: one local route per row, launches of whole tokens, a launch's rows grouped by expert.",
     "// Route-row layout kernels: one local route per row, whole tokens per launch, a launch's rows grouped by expert."),
    (RT,
     """// A token's routes stay in one launch: the next token opens a new launch once this many rows are laid out, so a
// launch holds at most LAUNCH_FILL_ROWS - 1 + TOPK = MAXM rows.""",
     "// The next token opens a new launch at this many rows; a token's routes stay in one launch, so <= MAXM rows each."),
    (RT,
     "// Tokens per block of the per-token layout kernels, one per thread; arbitrary.",
     "// Tokens per block (a thread each) of the per-token kernels; arbitrary."),
    (RT,
     "// The route-row layout of one call, in one int32 scratch buffer.",
     "// One call's route-row layout, in one int32 scratch buffer."),
    (RT,
     "// [launches * MAXM] global expert id of each row, -1 on unused rows",
     "// [launches * MAXM] global expert id, -1 on unused rows"),
    (RT,
     "// [tokens * TOPK] the rows of a token's local routes within its launch, slot order, then -1",
     "// [tokens * TOPK] rows of a token's local routes in its launch, slot order, then -1"),
    (RT,
     "// [launches * NEXP] the launch's first row of the expert, less its routes in earlier launches",
     "// [launches * NEXP] expert's first row in the launch, less its routes in earlier launches"),
    (RT,
     "// enough for every slot being local",
     "// enough if every slot is local"),
    (RT,
     """// The layout of a call's local routes, one row each, by five kernels. Packed in (token, slot) order, token t starts at
// start[t] and belongs to launch start[t] / LAUNCH_FILL_ROWS; in its launch a route's row is its expert's first row
// plus that expert's routes in the launch's earlier tokens (a stable sort by expert). A token's ids are distinct.""",
     """// A call's local routes, a row each, by five kernels: packed in (token, slot) order, token t starts at start[t], in
// launch start[t] / LAUNCH_FILL_ROWS; there a route's row = its expert's first row + that expert's routes in the
// launch's earlier tokens (stable sort by expert). A token's ids are distinct."""),
    (RT,
     """// Runs first (one block per chunk, one thread per token): inside the chunk, every token's start (left in
// token_launch) and every local route's count of earlier routes to its expert (left in token_rows); the chunk's
// routes per expert; every row marked unused.""",
     """// 1/5 (block per chunk, thread per token), chunk-local: token starts -> token_launch, each local route's earlier routes
// to its expert -> token_rows, routes per expert -> chunk_expert; all rows marked unused."""),
    (RT,
     """// Runs second (one warp, lane e): chunk_expert and chunk_start go from a chunk's own routes to those of the
// chunks before it; no launch has a first token or a row yet.""",
     "// 2/5 (one warp, lane e): chunk_expert, chunk_start := routes in earlier chunks; launches: no first token, no rows."),
    (RT,
     """// Runs third (one block per chunk, one thread per token): every token's launch and the launches' first tokens;
// token_rows goes to the count of earlier routes in the whole call; the chunk's routes per expert are added to
// the launches' rows, once per chunk and launch.""",
     """// 3/5 (block per chunk, thread per token): token launches, launches' first tokens; token_rows += earlier chunks' routes
// to the expert; launch_counts += the chunk's routes per expert, once per chunk and launch."""),
    (RT,
     "// The token before a launch's first one starts below the launch and has at most TOPK routes.",
     "// The token before a launch's first starts below it, with at most TOPK routes."),
    (RT,
     "// Runs fourth (one warp, lane e): each expert's first row in every launch.",
     "// 4/5 (one warp, lane e): each expert's first row in every launch."),
    (RT,
     "// Runs last (any grid): the rows, and every token's row list.",
     "// 5/5 (any grid): the rows and every token's row list."),
    # ---- expert_lending.cuh
    (EL,
     """// Experts a rank lends / borrows in a pass at most (the mask and pack kernels' loan lists). Not swept; on recorded
// routing plans within them leave the busiest rank 4% above the mean. Mirrored in ops/moe/muse_spark_expert_lending.py.""",
     """// Max experts a rank lends / borrows a pass (mask / pack kernels' loan lists). Not swept; on recorded routing plans
// these leave the busiest rank 4% above the mean. Mirrored in ops/moe/muse_spark_expert_lending.py."""),
    (EL,
     """/// \\brief (expert, split) pairs of a rank's loans: rows with row % kSplitUnits below `split` move their route to
/// `expert`. An unused pair holds an id no route has.""",
     """/// \\brief A rank's (expert, split) loans: routes to `expert` of rows with row % kSplitUnits < `split` move. Unused
/// pairs hold an id no route has."""),
    (EL,
     "// One row per thread; the block size is arbitrary.",
     "// One row per thread; block size arbitrary."),
    (EL,
     "/// \\brief Slot of the route of `row` that the borrower of `expert` takes over, or -1.",
     "/// \\brief Slot of `row`'s route the borrower of `expert` takes over, or -1."),
    (EL,
     "/// \\brief One packed slot with no route yet: every column not local, zero weights.",
     "/// \\brief A packed slot with no route yet: no column local, zero weights."),
    (EL,
     "/// \\brief Counts a pass's routes per expert and row unit (row % kSplitUnits); ids outside [0, num_experts) are skipped.",
     "/// \\brief Counts routes per expert and row unit (row % kSplitUnits); ids outside [0, num_experts) skipped."),
    (EL,
     """/// \\brief Counts, per block, the rows with a route a borrower takes over. Thread i of block b looks at row
/// b * blockDim.x + i; `muse_spark_borrowed_rows_pack_kernel` runs on the same grid and turns the counts into offsets.""",
     """/// \\brief Per-block counts of the rows with a route a borrower takes over (thread i of block b: row
/// b * blockDim.x + i); the pack kernel, on the same grid, turns them into offsets."""),
    (EL,
     """/// \\brief Packs the rows with a route a borrower takes over, one slot per row, in row order (as pack_borrowed_rows);
/// every slot is written by exactly one thread, the slots past the last taken row shared out over all threads.""",
     """/// \\brief Packs the rows with a route a borrower takes over, a slot each, in row order (as pack_borrowed_rows); each
/// slot written by one thread, the slots past the last taken row spread over all threads."""),
    (EL,
     "// Taken rows of each warp of this block, then of the blocks before this one and of all blocks.",
     "// Taken rows: per warp of this block, in earlier blocks, in all blocks."),
    (EL,
     "// A slot past the last taken row adds zeros; each names a different row, so the adds do not pile up on one.",
     "// Slots past the last taken row add zeros, each to a different row so the adds do not pile up on one."),
    (EL,
     "/// \\brief Loans from the flat list the Python op passes: (expert, split) pairs, already padded to kPairs.",
     "/// \\brief Loans from the Python op's flat list of (expert, split) pairs, padded to kPairs."),
    (EL,
     "/// \\brief Launches `muse_spark_route_histogram_kernel`; `histogram` must be zero on entry.",
     "/// \\brief Launches the route histogram kernel; `histogram` must be zero on entry."),
    (EL,
     """verify(histogram);
  const int64_t rows = num_rows.unwrap();
  if (rows == 0) return;
  // At most 1024 blocks; the kernel strides over the grid.""",
     """verify(histogram);
  const int64_t rows = num_rows.unwrap();
  if (rows == 0) return;
  // At most 1024 blocks; the kernel grid-strides."""),
    (EL,  # the same comment again: one copy is kept above
     """verify(ids).verify(out);
  const int64_t rows = num_rows.unwrap();
  if (rows == 0) return;
  // At most 1024 blocks; the kernel strides over the grid.
""",
     """verify(ids).verify(out);
  const int64_t rows = num_rows.unwrap();
  if (rows == 0) return;
"""),
    (EL,
     "/// \\brief Launches `muse_spark_lent_routes_mask_kernel`; `lent` holds kMaxLent (expert, split) pairs, flat.",
     "/// \\brief Launches the lent-routes mask kernel; `lent`: kMaxLent (expert, split) pairs, flat."),
    (EL,
     "/// \\brief Launches the borrowed-rows count and pack kernels; `borrowed` holds kMaxBorrowed (expert, split) pairs, flat.",
     "/// \\brief Launches the borrowed-rows count and pack kernels; `borrowed`: kMaxBorrowed (expert, split) pairs, flat."),
    # ---- nvfp4_experts_launch.cuh
    (LA,
     "// The weights and the per-device scratch every entry point takes.",
     "// Weights and per-device scratch of every entry point."),
    (LA,
     "// The banks: the 32 local experts, then up to RMAX replica rows (copies of other ranks' experts).",
     "// Banks: the 32 local experts, then up to RMAX replica rows (copies of other ranks' experts)."),
    (LA,
     "// [rows] fp32, 128 x the BF16 global scale of the gate/up weights",
     "// [rows] fp32, 128 x gate/up weights' BF16 global scale"),
    (LA,
     "// [rows] fp32, 128 x the BF16 global scale of the down weights",
     "// [rows] fp32, 128 x down weights' BF16 global scale"),
    (LA,
     "// uint8 scratch for the packed operand tiles",
     "// uint8 packed operand tile scratch"),
    (LA,
     "// Checks the operands and fills what every launch of a call shares; maps: [4] tensor maps (two banks x normal, wide).",
     "// Checks the operands, fills what all launches of a call share; maps: [4] tensor maps (2 banks x normal, wide)."),
    (LA,
     "// Not behind a static: a function-local static here is one object for every build in the process.",
     "// Not behind a static: a function-local static here is shared by every build in the process."),
    (LA,
     """// [m-tile row][granule][1152 B] views of the two weight banks (8-byte elements); a box is one granule of a W
  // unit's m-tile rows: 16 (maps 0, 1) or, for wide units, 8 (maps 2, 3).""",
     """// [m-tile row][granule][1152 B] views of the two weight banks (8-byte elements); box: one granule of a W unit's
  // m-tile rows, 16 (maps 0, 1) or 8 for wide units (maps 2, 3)."""),
    (LA,
     """/// \\brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts, for calls of several
/// launches: a launch is filled with local routes (one row each), not with tokens. Operands as in the Python op and
/// ExpertOperands; route_table: int32 scratch of RouteTable::ints(T); num_blocks: the device's SM count.""",
     """/// \\brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts, for multi-launch calls: launches
/// are filled with local routes (a row each), not tokens. Operands as in the Python op and ExpertOperands; route_table:
/// int32 scratch of RouteTable::ints(T); num_blocks: the device's SM count."""),
    (LA,
     """/// \\brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts (operands as in the Python op
/// and ExpertOperands; num_blocks: the device's SM count); calls larger than this build takes use the route-row build.""",
     """/// \\brief Weighted sum of the post-normed outputs of this rank's routed NVFP4 experts in one launch (operands as in the
/// Python op and ExpertOperands; num_blocks: SM count); larger calls use the route-row build."""),
    (LA,
     "// One launch: the route lists live in shared memory (MAXM tokens), and the A-only builds hold fewer.",
     "// One launch: route lists live in shared memory (MAXM tokens); A-only builds hold fewer."),
    # ---- nvfp4_experts_ptx.cuh
    (PT,
     """// relaxed arrive without a fence: every handoff through these barriers is shared-memory data (or a release of
// shared-memory reads); global-memory handoffs use their own release/acquire or sentinel checks""",
     """// relaxed, no fence: these barriers hand off only shared-memory data (or release shared-memory reads); global-memory
// handoffs use their own release/acquire or sentinel checks"""),
    (PT,
     "// arrive from lane 0 only, as a predicated instruction (no divergent branch inside wgmma pipelines)",
     "// lane 0 only, predicated (no divergent branch inside wgmma pipelines)"),
    (PT,
     "// support warps: wait with a suspend-time hint, so a waiting thread sleeps instead of taking the consumers' issue slots",
     "// support warps: suspend-time hint, so waiters sleep instead of taking the consumers' issue slots"),
    (PT,
     "// weights are read once per call: evict-first keeps activations, token tiles and intermediates in L2",
     "// weights read once per call: evict-first keeps activations, token tiles and intermediates in L2"),
    (PT,
     """// through L1 (.ca): another warp's later loads of these sectors hit L1 (measured: ~430 vs ~2900 cycles under the
// weight stream); .cg (above) bypasses L1""",
     """// .ca (through L1; .cg above bypasses it): other warps' later loads of these sectors hit L1 (measured ~430 vs ~2900
// cycles under the weight stream)"""),
    (PT,
     "// wgmma m64nNk16, f32 += bf16 (A: 4 registers per thread) x bf16 (B: shared memory); N / 2 accumulators per thread.",
     "// wgmma m64nNk16: bf16 A in 4 registers, B in shared memory; N / 2 f32 accumulators per thread."),
    (PT,
     """// B tile descriptor: K-major, no swizzle, core matrices of 8 tokens x 16 B; LBO (K halves) 128 B, SBO (8-token groups)
// 256 B""",
     "// B descriptor: K-major, no swizzle, 8-token x 16 B core matrices; LBO (K halves) 128 B, SBO (8-token groups) 256 B"),
    (PT,
     """// E5M3 scale byte (sf * 2^7) -> bf16x2 of sf * 2^119 in both halves (with the 2^126 code bias,
// code * scale = value * 2^-7)""",
     "// E5M3 scale byte (sf * 2^7) -> bf16x2 of sf * 2^119 in both halves (2^126 code bias: code * scale = value * 2^-7)"),
    (PT,
     "// inter / zbuf rows hold 0xFFFF (a bf16 NaN no computation here produces) until written; readers poll.",
     "// inter / zbuf rows hold 0xFFFF (a bf16 NaN nothing here produces) until written; readers poll."),
    (PT,
     "// fp32 -> BF16 (round to nearest even) -> fp32: the rounding points of the stock GEMM write-out",
     "// fp32 -> BF16 (RNE) -> fp32: the stock GEMM write-out's rounding points"),
    (PT,
     """// One lane's 8 codes of a k-step -> the 4 A registers (rows g, g+8, g, g+8), scaled, in 8 integer ops: a1 / a2's
// codes sit rotated by 10 / 13, and one multiply spreads a3's into place (three disjoint shifted copies, no carries).""",
     """// A lane's 8 codes of a k-step -> 4 scaled A registers (rows g, g+8, g, g+8): a1 / a2 by rotation (10 / 13), a3 by one
// multiply (three disjoint shifted copies, no carries)."""),
    (PT,
     """// Both rows' scales of a k-step group in one bf16x2 (row g low, g + 8 high), broadcast by HMUL2 operand selectors;
// k16 = 16 is kept opaque so the multiply stays an IMAD (FMA pipe), not a shift + add on the ALU pipe.""",
     """// Both rows' scales of a k-step group in one bf16x2 (row g low, g + 8 high), broadcast by HMUL2 operand selectors;
// k16 = 16 is opaque so the multiply stays an IMAD (FMA pipe), not shift + add (ALU pipe)."""),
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
