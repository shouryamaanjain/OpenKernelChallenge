#!/usr/bin/env python3
"""Condense kernel comment blocks of a PL9q11 tree (comments only; prove with rig/bench/proj_comment_check.py).
    trim_cuh_q11.py TREE"""
import sys

CSRC = "python/sglang/kernels/jit/csrc/muse_spark"
TRIMS = [
    (f"{CSRC}/expert_lending.cuh",
     """// Experts a rank lends / borrows in one pass at most: the sizes of the mask and pack kernels' loan lists. Not swept;
// on recorded routing plans within them leave the busiest rank 4% above the mean. Mirrored in
// kernels/ops/moe/muse_spark_expert_lending.py.""",
     """// Experts a rank lends / borrows in a pass at most (the mask and pack kernels' loan lists). Not swept; on recorded
// routing plans within them leave the busiest rank 4% above the mean. Mirrored in ops/moe/muse_spark_expert_lending.py."""),
    (f"{CSRC}/expert_lending.cuh",
     """/// \\brief Launches `muse_spark_borrowed_rows_count_kernel` and `muse_spark_borrowed_rows_pack_kernel`; `borrowed`
/// holds kMaxBorrowed (expert, split) pairs, flat.""",
     """/// \\brief Launches the borrowed-rows count and pack kernels; `borrowed` holds kMaxBorrowed (expert, split) pairs, flat."""),
    (f"{CSRC}/verify_attention.cuh",
     """// Speculative-verify attention of one Muse Spark attention-TP rank, fused QKV to output projection (see
// muse_spark_verify_attention.py): 8 query tokens per request, 8 query heads per KV head, head dim 64, FP8 E4M3
// paged KV cache with page size 1 and unit scales. Query and new cache rows are bit-identical to the stock chain;
// the output matches FA3's up to f32 sum order (P = ex2(S*cs + (8 - m)) in f32, unrounded row sum, e4m3 P for P.V).
// Key splits are computed on the device from cache_seqlens, so a launch plan does not depend on sequence lengths.""",
     """// Speculative-verify attention of one Muse Spark attention-TP rank, fused QKV to output projection (see
// muse_spark_verify_attention.py): 8 query tokens a request, 8 query heads a KV head, head dim 64, FP8 E4M3 paged
// KV cache (page size 1, unit scales). Query and new cache rows are bit-identical to the stock chain; the output
// matches FA3's up to f32 sum order (P = ex2(S*cs + (8 - m)) in f32, unrounded row sum, e4m3 P for P.V). Key splits
// come from cache_seqlens on the device: a launch plan does not depend on sequence lengths."""),
    (f"{CSRC}/verify_attention.cuh",
     """/// \\brief One layer's verify attention: QK-norm (+ RoPE), FP8 K/V cache write, attention, output norm and gate.
/// Tensors as in muse_spark_verify_attention (Python); `cos_sin` is [max_position, 64] fp32, cos half then sin half,
/// and `page_table` is read below `cache_seqlens - 8`. The `gpart` and `counter` workspaces are zero at first use.
/// kernel: 0 attn8, 1 attn8w, 2 lean8s; num_clusters: per request and KV head pair; norm_lanes: lanes per row of the
/// QK-norm reduction in the op this replaces (it fixes the fp32 sum order).""",
     """/// \\brief One layer's verify attention: QK-norm (+ RoPE), FP8 K/V cache write, attention, output norm and gate.
/// Tensors as in muse_spark_verify_attention (Python); `cos_sin` [max_position, 64] fp32, cos half then sin half;
/// `page_table` read below `cache_seqlens - 8`; workspaces `gpart` and `counter` zero at first use. kernel: 0 attn8,
/// 1 attn8w, 2 lean8s; num_clusters per request and KV head pair; norm_lanes: lanes per row of the replaced op's
/// QK-norm reduction (it fixes the fp32 sum order)."""),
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
