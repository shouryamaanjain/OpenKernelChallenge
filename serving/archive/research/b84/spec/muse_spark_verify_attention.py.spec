@@ 38-40
# attn8w (two consumers on alternate key tiles) pays for long per-CTA key ranges: measured
# on H100, the crossover lies between 2,200 and 3,300 keys per CTA.

@@ 106-108
    # lean8s (2 clusters of 16 small CTAs per KV head) wins while all of them run in the
    # first wave (measured on H100, 1 to 4 requests).

@@! 1-7
"""Speculative-verify attention of one Muse Spark attention-TP rank as one launch per layer.

For target-verify forwards of 8 tokens per request on Hopper, one kernel replaces the
chain fused QK-norm (+ RoPE), FP8 KV cache write, FlashAttention-3 and RMS-norm gate,
keeping its rounding points (see verify_attention.cuh).
"""

@@ 29-30
# Muse Spark's sliding window (keys a query sees, itself included); lean8s splits it over 16 CTAs.
