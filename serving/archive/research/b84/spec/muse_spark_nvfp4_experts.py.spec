@@! 1-9
"""Routed NVFP4 experts of one Muse Spark expert-parallel rank as one persistent kernel.

One launch replaces the Marlin chain (align, gate/up GEMM, SiLU, down GEMM, post-expert
finalize) for W4A16 on Hopper; calls above 1,024 tokens run as launches of local routes.
`pack_muse_spark_nvfp4_experts` only permutes codes and re-encodes block scales exactly,
and every BF16 rounding point of the chain is kept: outputs differ only by fp32 sum order.
"""

@@ 34-37
# Rows of a route-row launch (MAXM of that build). Each launch streams its experts again,
# so one should hold a whole call: 16,384 tokens (the largest default
# --chunked-prefill-size) put 16,384 routes on the mean of 8 ranks; 25% above is arbitrary.

@@ 41-42
# Kernel LAUNCH_FILL_ROWS: rows laid out before the next token opens a new launch.

@@ 62-63
# Kernel MAX_CALL_TOKENS of the multi-pass build (its 64 (expert, pass) entries).

@@ 120-122
    # Up to 32 tokens: builds without the wide-tile path, whose code alone costs several
    # percent of a call. All bounds are what the builds can hold, not tuning points.

@@ 342-343
        # Several launches, each filled with local routes (one row per route), not tokens.

@@! 157-161
    """E4M3 block scales -> the E5M3 bytes Marlin keeps: the high byte of
    ``fp16(scale * 2^7) << 1``, exact for every finite E4M3 value (sign shifted out)."""
