#!/usr/bin/env python3
"""Reserve bytes: comment-only shortenings of `#` lines the patch adds (never in kernels/ops/speculative/dflash.py).
    reserve.py check TREE            verify every old text sits at its line in TREE; print bytes per item
    reserve.py apply TREE [IDS...]   apply (all, or the listed ids) IN PLACE; for scratch copies only
Each item keeps every statement about precision, exactness, ordering or safety; only wording / redundancy goes.
"""
import sys

P = "python/sglang/"
ITEMS = [
    ("R1", "kernels/ops/attention/muse_spark_verify_attention.py", 32,
     ["# Sliding layers take one cluster per request and KV-head pair; larger is faster while",
      "# all fit the first wave (measured)."],
     ["# A cluster per request and KV head; larger is faster while all fit one wave (measured)."]),
    ("R2", "kernels/ops/attention/muse_spark_verify_attention.py", 99,
     ["    # lean8s (2 clusters of 16 small CTAs per KV head) wins while all run in the first",
      "    # wave (measured)."],
     ["    # lean8s (2 clusters of 16 CTAs per KV head) wins while all fit one wave (measured)."]),
    ("R3", "kernels/ops/communication/muse_spark_all_gather.py", 35,
     ["# SM90 pays the [M, N] gather inline: at TP8, 8192 wide, it outgrows the GEMM saving",
      "# past 64 rows (measured, H200); TP4 not measured."],
     ["# SM90 gathers inline: at TP8, 8192 wide, it loses past 64 rows (H200); TP4 unmeasured."]),
    ("R4", "srt/arg_groups/layernorm_sp_hook.py", 246,
     ["        # Marlin experts stay on their rank: SP gathers their input, reduce-scatters",
      "        # their output, no A2A dispatch."],
     ["        # Marlin experts stay local: SP gathers input, reduce-scatters output, no A2A."]),
    ("R5", "srt/layers/muse_spark/muse_spark_fp4_moe.py", 159,
     ["        # The persistent kernel's fixed shape: an EP rank of 32 experts, 4096 wide,",
      "        # top-8, BF16, on Hopper."],
     ["        # Persistent kernel: 32 experts per EP rank, 4096 wide, top-8, BF16, Hopper."]),
    ("R6", "srt/layers/muse_spark/muse_spark_fp4_moe.py", 200,
     ["        # Every rank's expert scales, by physical expert id; set after loading under",
      "        # --layernorm-sp-lend-experts."],
     ["        # Every rank's scales by physical id, set under --layernorm-sp-lend-experts."]),
    ("R7", "srt/layers/muse_spark/muse_spark_fp4_moe.py", 204,
     ["        # Every rank's experts_w13 / experts_w2, set with the scales; the peers' are",
      "        # views of their memory, not buffers."],
     ["        # All ranks' experts_w13 / experts_w2; the peers' are views of their memory."]),
    ("R8", "srt/environ.py", 1009,
     ["    # Muse Spark NVFP4 experts on Hopper: one persistent kernel per EP rank of 32 experts;",
      "    # other shapes, or False, run the Marlin chain."],
     ["    # Muse Spark NVFP4 experts on Hopper: one kernel per 32-expert EP rank; else Marlin."]),
    ("R9", "srt/environ.py", 1571,
     ["    # Muse Spark on Hopper: one kernel per 8-token verify attention block (QK-norm, FP8 KV",
      "    # write, attention, output gate); otherwise, or False, the stock chain."],
     ["    # A Hopper kernel per 8-token verify block: QK-norm, FP8 KV write, attention, gate."]),
    ("R10", "srt/layers/muse_spark/muse_spark_expert_lending.py", 216,
     ["    # Touch every peer table: peer access to a mapping is set up at its first use,",
      "    # else at the first loan from that rank."],
     ["    # Touch every peer table: peer access is set up at first use, else at a first loan."]),
    ("R11", "srt/layers/muse_spark/muse_spark_expert_replicas.py", 22,
     ["# The pass's last rows build the table (a prompt's opening routes unlike decode).",
      "# Arbitrary."],
     ["# A pass's last rows build the table (opening routes are unlike decode); arbitrary."]),
    ("R12", "kernels/ops/moe/muse_spark_nvfp4_experts.py", 63,
     ["# Larger calls run as route-row launches, which do not move experts to replicas."],
     ["# Larger calls run as route-row launches, which use no replicas."]),
    ("R13", "srt/models/dflash.py", 794,
     ["            # Rows an SP pass did not project; the cap is arbitrary, larger gathers take the",
      "            # NCCL path (same values)."],
     ["            # Rows an SP pass skipped; arbitrary cap; beyond, NCCL (same values)."]),
    ("R14", "srt/layers/muse_spark/muse_spark_expert_replicas.py", 180,
     ["        # Rows a request adds to a decode step: the draft block the target verifies."],
     ["        # Rows a request adds to a decode step: its verify block."]),
    ("R15", "kernels/ops/moe/muse_spark_nvfp4_experts.py", 59,
     ["# Kernel RMAX: bank rows after the local experts, for copies of other ranks' experts."],
     ["# Kernel RMAX: bank rows after the local experts, for other ranks' experts."]),
    ("R16", "kernels/ops/attention/muse_spark_verify_attention.py", 129,
     ["        # attn8 and attn8w have the same footprint, so one occupancy query serves both."],
     ["        # attn8 and attn8w share a footprint: one occupancy query serves both."]),
    ("R17", "srt/arg_groups/layernorm_sp_hook.py", 112,
     ["        # Lending and replicas need the NVFP4 expert kernel: NUM_LOCAL_EXPERTS per rank."],
     ["        # Lending and replicas need the NVFP4 expert kernel's experts per rank."]),
    ("R19", "srt/speculative/dflash_worker_v2.py", 747,
     ["        # Processors, penalties and masks see one request state at every row of a",
      "        # verify block; stop strings and a session's next prompt are taken per",
      "        # committed block. With any of them the emitted text depends on the",
      "        # proposals: no lookup."],
     ["        # Processors, penalties and masks see one request state per verify block; stop",
      "        # strings and a session's next prompt act per committed block. With any of",
      "        # them the emitted text depends on the proposals: no lookup."]),
    ("R20", "srt/environ.py", 1576,
     ["    # Split the unquantized DFLASH draft fc over the draft TP ranks and all-gather the slices."],
     ["    # Split the unquantized DFLASH draft fc over draft TP ranks; all-gather the slices."]),
    ("R21", "srt/model_executor/runner/base_cuda_graph_runner.py", 58,
     ["        # A collection can finalize a Triton kernel; unloading its module on a",
      "        # capturing stream is not permitted and invalidates the capture."],
     ["        # A collection can finalize a Triton kernel; unloading its module on a",
      "        # capturing stream invalidates the capture."]),
    ("R22", "srt/speculative/dflash_worker_v2.py", 327,
     ["        # lookup_plain: the worker's verdict that this batch's verify is a plain",
      "        # greedy argmax (set before every staging)."],
     ["        # lookup_plain: the verify is a plain greedy argmax (set before every staging)."]),
    ("R23", "srt/layers/muse_spark/muse_spark_expert_lending.py", 28,
     ["# Four 128-route passes; from a time model on recorded routing."],
     ["# Four 128-route passes (time model on recorded routing)."]),
]


def patch_bytes(lines):
    return sum(len(x) + 2 for x in lines)  # "+" and "\n" per added line


def main():
    mode, tree = sys.argv[1], sys.argv[2].rstrip("/")
    ids = set(sys.argv[3:])
    total, ok = 0, True
    # apply bottom-up per file so earlier line numbers stay valid
    for rid, f, ln, old, new in sorted(ITEMS, key=lambda it: (it[1], -it[2])):
        if mode == "apply" and ids and rid not in ids:
            continue
        path = f"{tree}/{P}{f}"
        src = open(path).read().split("\n")
        here = src[ln - 1: ln - 1 + len(old)]
        good = here == old
        ok &= good
        saved = patch_bytes(old) - patch_bytes(new)
        total += saved
        print(f"{rid:4s} {f}:{ln}  {'ok ' if good else 'MISMATCH'} saves {saved:3d} B; new max line {max(map(len, new))}")
        if mode == "apply" and good:
            src[ln - 1: ln - 1 + len(old)] = new
            open(path, "w").write("\n".join(src))
    print(f"total {total} B (line-level estimate; hunk headers may move it by a few bytes); all found: {ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
