@@ 1-14
// Speculative-verify attention of one Muse Spark attention-TP rank, fused QKV to output projection (see
// muse_spark_verify_attention.py): 8 query tokens per request, 8 query heads per KV head, head dim 64, FP8 E4M3
// paged KV cache with page size 1 and unit scales. Query and new cache rows are bit-identical to the stock chain;
// the output matches FA3's up to f32 sum order (P = ex2(S*cs + (8 - m)) in f32, unrounded row sum, e4m3 P for P.V).
// Key splits are computed on the device from cache_seqlens, so a launch plan does not depend on sequence lengths.

#@ banner (one line): dash run shortened, label kept
@@ 103
// ---- PTX helpers

#@ banner (one line)
@@ 338
// ---- merges and output

@@ 414-415
// One output row (token, query head), 16 threads x 4 dims: FA3's epilogue at v_scale 1, then the output norm-gate.

@@ 443-446
// ---- prologue (shared by both kernels)
// Bit-identical f32 sum of squares of the Triton _qk_rms_norm_fwd_kernel (4 warps), replaying its add tree for
// BLOCK_M 4 (32 lanes x 2 columns per row) or 8 (16 lanes x 4 columns); lane u holds columns 8u..8u+7.

@@ 474-476
// The stock chain's rounding points for one q / k row segment (8 columns per lane): norm -> bf16 -> [interleaved
// RoPE with the Triton kernel's fma contraction -> bf16]. cs4: the 4 (cos, sin) pairs of this lane's columns.

@@ 493-494
// All threads: stage the block's q, k, v rows, the new tokens' cache rows and positions, and this CTA's gate rows.

@@ 531-534
// Consumer threads: Q8 gets the 128 e4m3 query rows (64B-swizzled, per KV head); newkv the block's 16 K and 16 V
// e4m3 rows if this CTA attends to them, which the CTA whose range ends at the block's last key writes to the cache.

#@ banner (one line)
@@ 617
// ---- attn8: one consumer warpgroup per KV head

@@ 902-903
    // ---- push f32 partial rows (o, m, l) to their owner CTA: row (token 2*warp + hf, head h*8 + g)

#@ banner (one line)
@@ 964
// ---- attn8w: two consumer warpgroups on alternate tiles

@@ 1409-1413
// ---- lean8s: sliding window of exactly 2048 keys
// One 16-CTA cluster per (request, KV head, query half: 4 tokens, 32 query rows); each CTA takes 128 window keys,
// the last one also the block's 8 new keys. e4m3 converts exactly to f16 for mma.sync; all merges are in f32.

@@ 1457-1458
// Two P = ex2(S * cs + n) in f32 (n = 8 - m*cs, FA3's form): unrounded into the row sum, then e4m3 (as FA3) -> f16.

@@ 1837-1840
/// \brief Clusters of `cluster_size` CTAs of kernel 0 attn8, 1 attn8w or 2 lean8s that fit on the device at once;
/// 0 when the device cannot launch such a cluster.

@@ 1863-1880
/// \brief One layer's verify attention: QK-norm (+ RoPE), FP8 K/V cache write, attention, output norm and gate.
/// Tensors as in muse_spark_verify_attention (Python); `cos_sin` is [max_position, 64] fp32, cos half then sin half,
/// and `page_table` is read below `cache_seqlens - 8`. The `gpart` and `counter` workspaces are zero at first use.
/// kernel: 0 attn8, 1 attn8w, 2 lean8s; num_clusters: per request and KV head pair; norm_lanes: lanes per row of the
/// QK-norm reduction in the op this replaces (it fixes the fp32 sum order).

@@ 1618-1619
  // S = Q.K^T (raw units), this warp's 16 rows x 32 keys (+ 8 new); two accumulators per n-tile (dims 0-31, 32-63)
