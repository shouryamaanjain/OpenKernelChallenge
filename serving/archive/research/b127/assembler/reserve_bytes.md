# Reserve bytes (NOT applied): comment-only shortenings of `#` lines the patch adds

Assembler, Nov 19. Base: `research/b119/tree-cand26` / `patch-PL9q26.diff`. None in `kernels/ops/speculative/dflash.py`.
Every item keeps its statements about precision, exactness, ordering and safety; only wording or redundancy goes.

**Measured** (all 22 applied to a scratch copy of tree-cand26, patch rebuilt with `mkpatch.sh`): 399,811 -> 399,130 B,
exactly **681 B** saved; ASTs of all 11 touched files identical; `ruff format --check` (0.15.1) clean; `isort --check-only`
(7.0.0, repo settings) clean; no added line over 400 chars; every new line <= 88 chars.

Apply (to a scratch copy only): `python3 research/b127/assembler/reserve.py apply TREE [R1 R9 ...]`; `check TREE` verifies
that every old text still sits at its line. Items R19 and R22 are in `srt/speculative/dflash_worker_v2.py` (a file the
q27 delta also touches): use the others first (they give 604 B without R19 / R22).

| id | file:line (python/sglang/...) | old | new | bytes |
|---|---|---|---|---|
| R1 | kernels/ops/attention/muse_spark_verify_attention.py:32 | `# Sliding layers take one cluster per request and KV-head pair; larger is faster while`<br>`# all fit the first wave (measured).` | `# A cluster per request and KV head; larger is faster while all fit one wave (measured).` | 36 |
| R2 | kernels/ops/attention/muse_spark_verify_attention.py:99 | `# lean8s (2 clusters of 16 small CTAs per KV head) wins while all run in the first`<br>`# wave (measured).` | `# lean8s (2 clusters of 16 CTAs per KV head) wins while all fit one wave (measured).` | 22 |
| R3 | kernels/ops/communication/muse_spark_all_gather.py:35 | `# SM90 pays the [M, N] gather inline: at TP8, 8192 wide, it outgrows the GEMM saving`<br>`# past 64 rows (measured, H200); TP4 not measured.` | `# SM90 gathers inline: at TP8, 8192 wide, it loses past 64 rows (H200); TP4 unmeasured.` | 49 |
| R4 | srt/arg_groups/layernorm_sp_hook.py:246 | `# Marlin experts stay on their rank: SP gathers their input, reduce-scatters`<br>`# their output, no A2A dispatch.` | `# Marlin experts stay local: SP gathers input, reduce-scatters output, no A2A.` | 40 |
| R5 | srt/layers/muse_spark/muse_spark_fp4_moe.py:159 | `# The persistent kernel's fixed shape: an EP rank of 32 experts, 4096 wide,`<br>`# top-8, BF16, on Hopper.` | `# Persistent kernel: 32 experts per EP rank, 4096 wide, top-8, BF16, Hopper.` | 34 |
| R6 | srt/layers/muse_spark/muse_spark_fp4_moe.py:200 | `# Every rank's expert scales, by physical expert id; set after loading under`<br>`# --layernorm-sp-lend-experts.` | `# Every rank's scales by physical id, set under --layernorm-sp-lend-experts.` | 40 |
| R7 | srt/layers/muse_spark/muse_spark_fp4_moe.py:204 | `# Every rank's experts_w13 / experts_w2, set with the scales; the peers' are`<br>`# views of their memory, not buffers.` | `# All ranks' experts_w13 / experts_w2; the peers' are views of their memory.` | 47 |
| R8 | srt/environ.py:1009 | `# Muse Spark NVFP4 experts on Hopper: one persistent kernel per EP rank of 32 experts;`<br>`# other shapes, or False, run the Marlin chain.` | `# Muse Spark NVFP4 experts on Hopper: one kernel per 32-expert EP rank; else Marlin.` | 55 |
| R9 | srt/environ.py:1571 | `# Muse Spark on Hopper: one kernel per 8-token verify attention block (QK-norm, FP8 KV`<br>`# write, attention, output gate); otherwise, or False, the stock chain.` | `# A Hopper kernel per 8-token verify block: QK-norm, FP8 KV write, attention, gate.` | 80 |
| R10 | srt/layers/muse_spark/muse_spark_expert_lending.py:216 | `# Touch every peer table: peer access to a mapping is set up at its first use,`<br>`# else at the first loan from that rank.` | `# Touch every peer table: peer access is set up at first use, else at a first loan.` | 41 |
| R11 | srt/layers/muse_spark/muse_spark_expert_replicas.py:22 | `# The pass's last rows build the table (a prompt's opening routes unlike decode).`<br>`# Arbitrary.` | `# A pass's last rows build the table (opening routes are unlike decode); arbitrary.` | 12 |
| R12 | kernels/ops/moe/muse_spark_nvfp4_experts.py:63 | `# Larger calls run as route-row launches, which do not move experts to replicas.` | `# Larger calls run as route-row launches, which use no replicas.` | 16 |
| R13 | srt/models/dflash.py:794 | `# Rows an SP pass did not project; the cap is arbitrary, larger gathers take the`<br>`# NCCL path (same values).` | `# Rows an SP pass skipped; arbitrary cap; beyond, NCCL (same values).` | 51 |
| R14 | srt/layers/muse_spark/muse_spark_expert_replicas.py:180 | `# Rows a request adds to a decode step: the draft block the target verifies.` | `# Rows a request adds to a decode step: its verify block.` | 19 |
| R15 | kernels/ops/moe/muse_spark_nvfp4_experts.py:59 | `# Kernel RMAX: bank rows after the local experts, for copies of other ranks' experts.` | `# Kernel RMAX: bank rows after the local experts, for other ranks' experts.` | 10 |
| R16 | kernels/ops/attention/muse_spark_verify_attention.py:129 | `# attn8 and attn8w have the same footprint, so one occupancy query serves both.` | `# attn8 and attn8w share a footprint: one occupancy query serves both.` | 9 |
| R17 | srt/arg_groups/layernorm_sp_hook.py:112 | `# Lending and replicas need the NVFP4 expert kernel: NUM_LOCAL_EXPERTS per rank.` | `# Lending and replicas need the NVFP4 expert kernel's experts per rank.` | 9 |
| R19 | srt/speculative/dflash_worker_v2.py:747 | `# Processors, penalties and masks see one request state at every row of a`<br>`# verify block; stop strings and a session's next prompt are taken per`<br>`# committed block. With any of them the emitted text depends on the`<br>`# proposals: no lookup.` | `# Processors, penalties and masks see one request state per verify block; stop`<br>`# strings and a session's next prompt act per committed block. With any of`<br>`# them the emitted text depends on the proposals: no lookup.` | 31 |
| R20 | srt/environ.py:1576 | `# Split the unquantized DFLASH draft fc over the draft TP ranks and all-gather the slices.` | `# Split the unquantized DFLASH draft fc over draft TP ranks; all-gather the slices.` | 7 |
| R21 | srt/model_executor/runner/base_cuda_graph_runner.py:58 | `# A collection can finalize a Triton kernel; unloading its module on a`<br>`# capturing stream is not permitted and invalidates the capture.` | `# A collection can finalize a Triton kernel; unloading its module on a`<br>`# capturing stream invalidates the capture.` | 21 |
| R22 | srt/speculative/dflash_worker_v2.py:327 | `# lookup_plain: the worker's verdict that this batch's verify is a plain`<br>`# greedy argmax (set before every staging).` | `# lookup_plain: the verify is a plain greedy argmax (set before every staging).` | 46 |
| R23 | srt/layers/muse_spark/muse_spark_expert_lending.py:28 | `# Four 128-route passes; from a time model on recorded routing.` | `# Four 128-route passes (time model on recorded routing).` | 6 |
| | **total** | | | **681** |
