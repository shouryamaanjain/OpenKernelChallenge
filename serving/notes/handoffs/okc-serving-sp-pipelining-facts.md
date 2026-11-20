---
name: okc-serving-sp-pipelining-facts
description: "Facts behind the pipelined SP attention collectives (Nov 15 2026) - torch 2.14 NCCL stream semantics, what the rig can and cannot test, GEMM slowdown under a collective's blocks, expected gain"
metadata:
  node_type: memory
  type: project
  originSessionId: b4eabac4-3a0e-4bb8-aefa-10559eea4986
  modified: 2026-11-15T07:08:03.825Z
---

Measured on 2026-11-15 while building the pipelined sequence-parallel (SP) attention collectives for the serving track (see [[okc-serving-work-state]], [[okc-serving-score-frontier-and-sp]]).

- **torch 2.14.1 c10d NCCL semantics (judge image):** a blocking collective (`async_op=False`) runs on the *calling* stream and returns to the host at once (0.08 ms while a peer lags 300 ms); work on another stream proceeds meanwhile. `async_op=True` makes the *next host call* block until the collective ends, so it cannot be used for overlap. Probes: `rig/tests/sp_stream_probe.py`, `sp_pipeline_probe.py`.
- **torch's fused symmetric-memory ops** (`fused_all_gather_matmul` / `fused_matmul_reduce_scatter`) cannot run on the rig: `CUDASymmetricMemoryAllocator::rendezvous: detected allocations from overlapping devices from different ranks` (ranks share one GPU). Standalone multi-rank NCCL on one GPU needs `NCCL_MULTI_RANK_GPU_ENABLE=1`.
- **Design that is rig-testable:** issue the qkv all-gather / o_proj reduce-scatter as P sub-collectives over row sub-blocks on a side stream; the GEMM of one sub-block overlaps the others' transfers. Two trees: `wt-b` (rank-major sub-blocks + reorder copies; `patch-P.diff` 790a0921c213c9a5, `snap-P1`) and `wt-c` (block-cyclic row layout: each sub-collective is a contiguous token range, no copies, `apply_into` writes the GEMM in place; experts use rank-major gathers). Both are bit-identical to patch-N at 4 ranks on the rig (eager and graph-replayed, 8K chunks = 2 parts, 16K = 4 parts); on the judge wt-c may differ by ring summation order.
- **GEMM under a collective's blocks** (`rig/bench/gemm_under_hold.py`, stand-in kernel of 8-32 blocks x 640 threads): qkv GEMM slows x1.21-1.37 at 16,384 rows, x1.45 at 8,192, x1.85 at 4,096 and below; o_proj x1.13-1.36 / x1.24-1.44 / x1.36-1.5; stream priority makes no difference; even 8 held blocks trigger it (tail effect). So overlap pays most where the collective comes *after* the GEMM (o_proj: bound by the reduce-scatter) and little where the GEMM comes after (qkv).
- **Expected gain** with that contention: ~0.4 ms of ~10.3 ms per layer of a 16K chunk (-3.9% chunk, ~+2.4% score); up to ~0.6 ms if the judge's NCCL disturbs the GEMM less. NCCL reference numbers (research/b38/nccl.md): all-gather / reduce-scatter ~350 GB/s bus bandwidth at 256 MiB on 8xH100 (0.67 ms each), ~320 at 64 MiB.
- **Other results the same day:** decode experts on recorded decode routing cost 8 us + 9.06 us per distinct local expert on the H100 = 3.12 TB/s (93% of nominal): at the floor. Rebalancer policies beyond one early rebalance (cumulative / backoff) gain 1.5% of expert time for three more stalls; placements do not generalize across prompts (out-of-sample busiest/mean 1.42-1.44 vs 1.525 none). Later-turn host path at 80K ids: only 17-24 ms removable, all in the API process (research/b39).
- **Rig traps:** the small expert builds (rows8 / rows32) hang the GPU on a routing with repeated expert ids inside one token (benchmarks must capture with valid routing). `pkill -f PATTERN` kills its own shell when the pattern also appears in the command line or a heredoc of the same command: use pid files or `ps | grep` in a separate call.
