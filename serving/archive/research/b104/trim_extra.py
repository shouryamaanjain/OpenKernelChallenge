#!/usr/bin/env python3
"""Fix-ups after the second prose pass of PL9q12 (b104): the expert kernel's file header says again what the file is
(one persistent kernel per EP rank) and what calls it; a verify-attention comment again matches its check. Comments only.
    trim_extra.py TREE"""
import importlib.util
import os
import sys

CSRC = "python/sglang/kernels/jit/csrc/muse_spark"
TRIMS = [
    (f"{CSRC}/nvfp4_experts.cuh",
     "// Routed NVFP4 experts (muse_spark_nvfp4_experts.py): keeps every Marlin BF16 rounding, only fp32 sum order differs.\n",
     "// Routed NVFP4 experts of one Muse Spark EP rank as one persistent kernel (muse_spark_nvfp4_experts.py); keeps\n"
     "// every BF16 rounding of the Marlin chain it replaces: only fp32 sum order differs.\n"),
    # trim_cuh_B dropped "sliding-window", which is what the CHECK_HOST below it tests.
    (f"{CSRC}/verify_attention.cuh",
     "  // attn8w has no RoPE path.\n",
     "  // attn8w has no sliding-window or RoPE path.\n"),
    # Audit L2 (research/b90/AUDIT-PL9q12.md): trim_cuh_B's brief said this entry IS the route-row entry's sum.
    (f"{CSRC}/nvfp4_experts_launch.cuh",
     "/// \\brief The route-row entry's sum in one launch (num_blocks: SM count); larger calls use the route-row build.\n",
     "/// \\brief The same sum in one launch (num_blocks: SM count); larger calls use the route-row entry.\n"),
    # Audit L3: the reason for the 64-row cap (trim_docs_C2 dropped it; without it 64 reads like load tuning).
    ("python/sglang/kernels/ops/communication/muse_spark_all_gather.py",
     "# SM90 pays the [M, N] gather inline. Measured at TP8; TP4 not measured.\n",
     "# SM90 pays the [M, N] gather inline: at TP8, 8192 wide, it outgrows the GEMM saving\n"
     "# past 64 rows (measured, H200); TP4 not measured.\n"),
    # Audit L7: ungrammatical after trim_docs_C2.
    ("python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py",
     "    # Touch every peer table: peer access to a mapping is set up at first use,\n"
     "    # otherwise the first loan from that rank.\n",
     "    # Touch every peer table: peer access to a mapping is set up at its first use,\n"
     "    # else at the first loan from that rank.\n"),
]

# Four more found by an independent review of the second pass (review_fixes.py: 2 misleading, 2 ambiguous).
_spec = importlib.util.spec_from_file_location(
    "review_fixes", os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_fixes.py"))
_rf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rf)
TRIMS += [(rel, old, new) for rel, old, new, _why in _rf.FIXES]


def main():
    tree = sys.argv[1].rstrip("/")
    saved = 0
    for rel, old, new in TRIMS:
        path = f"{tree}/{rel}"
        text = open(path).read()
        if text.count(new) == 1 and old not in text:
            continue
        assert text.count(old) == 1, (rel, old[:50], text.count(old))
        assert all(len(x) <= (120 if rel.endswith('.cuh') else 92) for x in new.split("\n")), (rel, new[:50])
        open(path, "w").write(text.replace(old, new))
        saved += len(old) - len(new)
    print(f"saved {saved} B")


if __name__ == "__main__":
    main()
