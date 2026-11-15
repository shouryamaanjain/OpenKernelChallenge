# Batch 58 job 1: does a negative global scale keep its sign? Yes, on every rig path (V)

Model: `rig/models/muse-L5-e128-reals`. I read the checkpoint headers and values for layers 0-4:
- `experts.gate_up_proj_weight_scale_2` is F32 `[128, 2]`.
  - It holds +1 for even experts and -1 for odd experts.
  - Both columns are equal in every layer.
- `experts.down_proj_weight_scale_2` is F32 `[128]`, all +1.

With 128 experts over 4 ranks, each rank holds 32 local experts, so `use_experts_kernel` holds on the rig. Source:
wt-g (snap-V3 is the same in these spots).

## The path, step by step

| Step | Code | What happens to the sign |
|---|---|---|
| Load | `models/muse_spark.py:1746-1776` `_copy_expert_stack` (every `.experts.` tensor the per-expert path does not take; call at :2002-2003) | `narrow` to the EP slice, or `index_select` by the static placement (the same ids as the weights), then `param.data.copy_`. Kept. The parameter is `(n, 2)` float32 (`muse_spark_nvfp4_moe.py:111`). |
| Hook | `muse_spark_nvfp4_moe.py:148-176` `_process_weights_for_experts_kernel` | `pack_muse_spark_nvfp4_experts` receives the codes and the **block** scales only. No global scale is folded in. `gate_scale = gate_up_proj_weight_scale_2[:, 0]` becomes `experts_w13_scale`; `down_proj_weight_scale_2` becomes `experts_w2_scale`. |
| Kernel form | `kernels/ops/moe/muse_spark_nvfp4_experts.py:216-218` `kernel_global_scale` | `bf16(g) -> fp32 x 128`. Kept, and ±1 is exact in bf16. |
| Block-scale bytes | `_scale_bytes` (E4M3 -> E5M3, "the sign is shifted out") | Applies only to the block scales inside `_pack_matrix`. It never touches the global scales. |
| Kernel load | `nvfp4_experts.cuh:1980-1981` | `cp_async4` of the raw floats `p.gs1` / `p.gs2` into shared memory. No conversion. |
| A path, W13 | `nvfp4_experts.cuh:1154-1161` | `ga = rb(rb(v) * gsc)`, the same for gate and up; then `swiglu_a(g, u) = g / (1 + exp(-g)) * u` (:1142-1144). |
| A path, W2 | `:1164-1171` | `z = rb(v) * gsc` |
| W path, W13 | `:1187-1201` `epilogue_w13c` | the same multiply, then `ga / (1 + exp(-ga)) * ua` |
| W path, W2 | `:1214-1230` `epilogue_wc` | `rb(acc) * gsc` |
| `rb` | `nvfp4_experts_ptx.cuh:321-323` | a bf16 round trip; keeps the sign |
| Lending | `muse_spark_expert_lending.py:205-206, 229-235, 261-262` | `experts_w13_scale.tolist()` (the kernel form, signed) is gathered per rank into `experts_w13_scale_all`, indexed by physical id. `scratch.w13_scale[slot]` is assigned from that table. Kept. |

**What is absent:**
- the kernel never uses `gs1` / `gs2` anywhere else: no `abs` / `fabs`, no `max` / `min` / clamp, no division;
- no unsigned packing of the global scales;
- every build uses these same epilogues: rows8 / rows32 (A only, MPASS) use the A epilogue; full / route_rows use both.

**Caveat: column 1 is never read.** The kernel applies column 0 (the gate's scale) to both gate and up.
- In this model the columns are equal, so the kernel matches the reference.
- A model with signs only in column 1 would be invisible to the kernel. Such a model would also disagree with an HF
  reference.
- The Marlin fallback is not the rig path for this model.

## What a flipped lookup would show (with this model's pattern)

Correct output for an expert with s = -1 on gate and up: silu(-g)·(-u) = g·u·σ(-g). A wrong lookup gives
g·u·σ(g) instead (or the other way round).

**Per feature, the wrong value is the correct one × e^{±g}.** This factor varies from feature to feature, so the
post-expert RMSNorm does not cancel it.
- **Saturated SiLU (|g| ≫ 1):** the wrong value is g·u for g > 0 where the correct one is ≈ 0, and the reverse for
  g < 0. Strongly visible.
- **Linear regime (|g| ≪ 1):** the leading term g·u/2 is the same either way. Only the ±g²u/4 term flips, a relative
  error of about |g|. Real activations at layer scale have |g| of order 1, so it shows.

**A stronger control, if wanted:** alternate `down_proj_weight_scale_2` too. Example pattern by expert id mod 4:
(+,+), (-,+), (+,-), (-,-).
- A sign on the down scale flips z. RMSNorm is odd, so the expert's whole contribution flips sign: visible for every
  token in any SiLU regime.
- It tests the w2 lookup (`experts_w2_scale_all`) independently of the w13 lookup.
