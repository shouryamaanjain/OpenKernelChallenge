#!/usr/bin/env python3
"""Size reserve for the final PL9q12a / PL9q12 rebase (b104): fact-preserving condensations, applied only when a build
would otherwise exceed 399,900 B. Comments / docstrings only (prove with identity_check_q12.py).
    trim_reserve.py TREE [full]      (full: also the PL9q12-only entry, the expert kernel header of trim_extra.py)"""
import sys

L = "python/sglang/srt/layers/layernorm_sp.py"
TRIMS = [
    ("python/sglang/srt/entrypoints/api_contract.py",
     "# The generated decoder checks token ids one Python call each (about 9 ms at 80K ids); ids it\n"
     "# would accept become the accepted [] in the same key position, so only its own errors remain.\n",
     "# The generated decoder checks ids one Python call each (~9 ms at 80K ids); ids it would\n"
     "# accept become the accepted [] in the same key position: only its own errors remain.\n"),
    (L,
     "# Between graph segments the collectives take the eager route (torch.distributed), not\n"
     "# PyNccl inside the graph: capture stays free of rank-coupled work, outputs in its pool.\n",
     "# Between graph segments collectives go eager (torch.distributed), not PyNccl in the\n"
     "# graph: capture stays free of rank-coupled work, outputs in its pool.\n"),
    (L,
     "# Bytes per second a rank must take in over CUDA IPC for the transport to be\n"
     "# used. Arbitrary: far below NVLink's rate, far above a copy staged on the host.\n",
     "# Bytes per second a rank must take in over CUDA IPC to use the transport.\n"
     "# Arbitrary: far below NVLink's rate, far above a host-staged copy.\n"),
    (L,
     "    at a small and a large message size: NCCL connects a protocol at its first use,\n"
     "    otherwise inside the first prefill of that size.\"\"\"",
     "    at a small and a large size: NCCL connects a protocol at first use, else inside\n"
     "    the first prefill of that size.\"\"\""),
]
FULL = [
    ("python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh",
     "// every BF16 rounding of the Marlin chain it replaces: only fp32 sum order differs.\n",
     "// every Marlin BF16 rounding: only fp32 sum order differs.\n"),
]


def main():
    tree = sys.argv[1].rstrip("/")
    saved = 0
    for rel, old, new in TRIMS + (FULL if "full" in sys.argv[2:] else []):
        path = f"{tree}/{rel}"
        text = open(path).read()
        if text.count(new) == 1 and old not in text:
            continue
        assert text.count(old) == 1, (rel, old[:50], text.count(old))
        open(path, "w").write(text.replace(old, new))
        saved += len(old) - len(new)
    print(f"saved {saved} B")


if __name__ == "__main__":
    main()
