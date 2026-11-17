# Decode projection kernels in plain BF16: port report (helper, Nov 17; saved by the main session)

Result: the ROUTER kernel ships; qkv_gate and o_proj do not (no gain in plain BF16). Tree `wt-proj`, patch
`patch-PROJ1.diff` 47f1ba1cf7f607a0 = 403,445 B: 3,445 B OVER the limit, not submittable as is.

Timing: one CUDA graph per op, L2 evicted before each replay, ~150 us near-idle gap (decode-like duty cycle, far
below the power cap), median of 200, fixed cost subtracted (`rig/bench/proj_duty.py`). H100, microseconds:

| kernel | m=8 | m=32 | m=128 | m=256 |
|---|---|---|---|---|
| qkv_gate stock (cuBLAS split-K + reduce) | 15.68 | 16.38 | 18.50 | 19.39 |
| o_proj stock (cuBLAS) | 6.30 | 6.69 | 7.06 | 8.13 |
| router stock (TF32 cuBLAS + reduce at m <= 8; forward_split2, five kernels, above) | 8.93 | 14.14 | 15.06 | 15.73 |
| router new | 6.24 | 7.71 | stock kept | stock kept |

Router new at m = 2 / 16: 6.08 / 6.18 (stock 7.14 / 13.47); m = 1 and m > 32 keep stock.

- Kernel `kernels/jit/csrc/muse_spark/router_logits.cuh`, op `kernels/ops/gemm/muse_spark_router_logits.py`
  (SM90 only), dispatch in `MuseSpark1xRouter.forward` / `forward_split2`, compiled before graph capture.
  One launch, reads the FP32 router weight once, FP32 accumulation in a fixed order. Same products as stock:
  FP32 input (m = 2..8) with both operands rounded to TF32 RNE as cuBLAS does there (probe
  `proj_tf32_probe.py`); BF16 input (m <= 32) with the weight split in registers into the hi / lo halves that
  `_build_split2` stores.
- NOT bit-identical to stock: FP32 summation order differs. Max |ours - stock| / sum|x w|: 3.7e-8..1.3e-7 (TF32
  path), 1.1e-7..3.9e-7 (split path). Error against FP64 equals stock's (TF32) or is slightly smaller (split).
  Top-8 sets equal on all non-degenerate rows tested (105 TF32, 1,584 split). compute-sanitizer memcheck /
  racecheck / synccheck: 0 errors. Graph replay equals eager.
- Per layer (inferred, the router is on the side stream and the main stream waits ~10 us for it at 1 request):
  at most -2.7 us at m = 8, -6.4 us at m = 32: -0.17 / -0.40 ms per decode step. Not measured on 8 ranks.
- Why qkv_gate / o_proj do not ship: register loads of the plain weight stream 37.7 MB in 14.5-15.4 us against
  12.0 with contiguous rows (cuBLAS 15.7); ncu shows DRAM 60% busy, warps stalled on load latency. The
  kernel-track kernels had a repacked weight layout (a second weight copy). Staging through shared memory would
  bound qkv_gate at ~12 us (-3.5 us at m = 8), o_proj at ~-1 us. Not built (`research/b88/generic_v3/`).
- Bytes: +14,000 B (kernel 9,081, op 2,745, registry 625, hooks 1,578); freed 8,828 B of comments in six kernel
  files, code proven identical two ways (`rig/bench/proj_comment_check.py`, `logs/comment_check.out`). Missing
  ~3.5 KB: more comments in nvfp4_experts.cuh, or docstrings of the patch's own Python files (~20 KB there), or
  dropping the TF32 path (-1.1 KB, loses m <= 8).
- End to end: TP1, 5-layer dummy Muse + DFlash: ready in 100 s, 1 x 64 and 4 x 96 tokens returned, profiles show
  the new kernel inside the graphs. Dummy weights: startup and decode proven, not agreement.
- Unverified: TF32 rounding of cuBLAS on the H200 at m = 2..8 (if it were full FP32 there, the TF32 path would
  be lower precision than stock: a load-time probe could guard it); the gain on 8 ranks; greedy agreement on real
  weights; near-tie flips of the top-8 (~1e-7 relative; stock's own order changes with batch size).
