# Batch 74 job 3: replica planner step sets; origin comments; the NEXP = 32 gate

## Step sets on recorded routing (helper, CPU; `research/b74/planner/stepset_study.{py,out,json}`, `summary.out`, `stepset_timing.out`)

**Setup.**
- Inputs: all 25 conversations, with the planner's source rule (p1last8k: the last 8,192 rows of the first 16,384-row
  pass, as in b69) and the night1 decode steps.
- Check: a parametrised copy of `plan_replicas` equals snap-X10's in 13,500 / 13,500 builds, and S0 reproduces b69.

**Busiest-rank experts per verify step at B = 1 / 4 / 16 / 32:**

| R | S0 = (1, 4, 16, 32) | S1 = (1, 2, ..., 32) − S0 | S2 = (1, 2, ..., 64) − S0 |
|---|---|---|---|
| none | 7.37 / 14.03 / 21.03 / 23.84 | | |
| 2 | 6.18 / 12.20 / 19.07 / 21.97 | +.002 / −.009 / −.021 / −.020 | +.001 / −.011 / −.023 / −.021 |
| 3 | 5.90 / 11.76 / 18.56 / 21.48 | +.004 / +.003 / −.004 / −.007 | +.005 / +.001 / −.009 / −.013 |
| 4 | 5.71 / 11.46 / 18.20 / 21.13 | +.003 / −.001 / −.003 / −.003 | +.003 / −.001 / −.003 / −.003 |

- **Conclusion: within 0.023 experts everywhere, below your 0.1 bar.** Your shipped rule (1..128 at 8 rows) is the same
  family; your own 12-layer run is likewise neutral.
- **Noise:** five null replicates (re-sampled request groupings, source shifted 2 / 4 rows) spread the means by up to
  0.013.
- **Table entries:** 52-69% of the (expert, host) entries differ from S0, but only about 10% of the experts do. The
  rest is the round-robin host deal cascading. A 2-row source shift changes as many entries (55-70%), so entry identity
  is not a meaningful measure.

**Other rules, against S0** (R = 2 / R = 4, at B = 1 / 4 / 16 / 32):

| Rule | R = 2 | R = 4 |
|---|---|---|
| Plain sum (no inverse-mean weighting) | +.004 / −.019 / −.055 / −.060 | +.004 / −.010 / −.032 / −.039 |
| Equal weight per load | +.036 / −.024 / −.134 / −.158 | +.035 / .000 / −.077 / −.099 |
| Uniform over the 20 captured graph sizes ≤ 32 | +.078 / +.003 / −.164 / −.205 | +.081 / +.040 / −.075 / −.112 |

- **Plain sum** beats S0 beyond the noise at B ≥ 4 in 21-25 of 25 conversations, but only by 0.03-0.07 experts
  (≤ 0.3%). An optional simplification, not a multiplier.
- **The frequency weightings** trade B = 1 for B = 16 / 32, and B = 1 gets worse in all 25 conversations: about ±0.05%
  of the score. Not adopted.

**Plan time per layer** (median, loaded host, R = 2 / 3 / 4):

| Rule | ms per layer | 60 layers |
|---|---|---|
| S0 | 7.8 / 11.2 / 14.7 | 0.50 / 0.73 / 0.97 s |
| S1 / S2 | 10.6-10.7 / 15.2-15.3 / 19.9-20.0 | 0.68 / 0.99 / 1.31 s |

That is once per server, in the first lending pass. The 1..128 set adds two more batch sizes than S2, so expect about
+10-15% on S2's time. That matches your 15.8 → 23.1 ms.

`research/b69/table/table_v2_check.py` uses the old positional `plan_replicas` signature. It is only a historical
tool: the helper's `stepset_study.py` carries its own copy.

## Origin comments (as in snap-X12 / X13; suggested edits)

| Constant | Current comment | Verdict / suggested one-liner |
|---|---|---|
| `RMAX` (cuh) | "replica rows a bank can hold after its NEXP own experts; arbitrary, each row gains less" | Right: the study shows gains of −0.28 / −0.19 experts at B = 1 for rows 3 and 4. Optional addition: "; a row is 28.3 MB per MoE layer". |
| `MAX_CTAS` = 135 | "persistent grid size the schedule's per-CTA arrays hold (H100, H200: 132 SMs)" | Fine. |
| `kMaxLent` / `kMaxBorrowed` | "the sizes of the mask and pack kernels' loan lists. Not swept; on recorded routing plans within them leave the busiest rank 4% above the mean" | Fine if the 4% is your measurement; I could not reproduce it here. Batch 47's time model found "6 loans never worse than 4", so "Not swept" is accurate for the kernel sizes. |
| `_MIN_MOVED_ROUTES` = 512 | "512 is four of the kernel's 128-route passes; not swept" | Batch 47 did sweep it in a time model on recorded routing: 256 ≤ 512 < 1024, with 256 marginally best. Suggest: "512 is four of the kernel's 128-route passes; a time model on recorded routing put 256 and 512 within 1%". |
| `_MAX_ROWS_PER_LAUNCH` = 20480 | "a 16,384-token chunk (the default --chunked-prefill-size on large GPUs) puts 16,384 routes on the mean rank of 8; 25% above that is arbitrary" | **Inaccurate for the GPUs this kernel runs on.** Stock's default is 16,384 only at ≥ 160 GB (`arg_groups/memory_hook.py`); it is 8,192 on H100 / H200, the only GPUs the kernel accepts. Suggest: "one launch should hold a whole call: 16,384 tokens (the largest default --chunked-prefill-size) put 16,384 routes on the mean of 8 ranks; 25% above that is arbitrary". |
| `SOURCE_ROWS` = 8192 | (your plain-choice note) | Fine. |

## The NEXP = 32 gate

**What exists (V, `layers/muse_spark/muse_spark_fp4_moe.py` L159-170).** `use_experts_kernel` requires:
- `num_local_experts == experts_kernel.NUM_LOCAL_EXPERTS` (32);
- hidden and intermediate size 4096, top-8, SM90, BF16, group size 16, and the post-norm form.

So the kernel itself never runs at another shape.

**What is missing.** Lending (`sp_lends_experts = flag and nvfp4_checkpoint and use_experts_kernel`) and the replica
banks (allocated only in `_process_weights_for_experts_kernel`) silently do nothing when the kernel is off. Muse at
TP4 / EP4 is one example: 256 / 4 = 64 local experts, while SP accepts TP4 / EP4. A clear refusal belongs in
`handle_layernorm_sp`, after the lending block (`hf_text_config.num_local_experts` is Muse's total expert count, 256):

```python
    if cfg.layernorm_sp_lend_experts:
        from sglang.kernels.ops.moe.muse_spark_nvfp4_experts import NUM_LOCAL_EXPERTS

        # Lending and replicas run inside the NVFP4 expert kernel: 32 experts per EP rank.
        num_experts = model_config_of(server_args).hf_text_config.num_local_experts
        if num_experts != NUM_LOCAL_EXPERTS * cfg.ep_size:
            raise ValueError(
                "--layernorm-sp-lend-experts needs "
                f"{NUM_LOCAL_EXPERTS} routed experts per expert-parallel rank; got "
                f"{num_experts} experts over EP{cfg.ep_size}."
            )
```

- **Coverage:** the replicas flag already requires lending, so this covers both.
- **Not gated here:** the SM90 / BF16 / group-size conditions need the device or the checkpoint and stay in the layer.
  On a non-Hopper GPU the flags remain inert, as now.
- **Alternative:** a one-line `logger.warning` in the layer when the flag is set but `use_experts_kernel` is False.
