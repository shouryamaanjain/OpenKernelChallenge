# Batch 50 jobs 2 and 3: check-3 predictions for patch-U, and PR notes on the 5-file delta

## Job 2: predictions (written Nov 15, about 13:00 UTC, before the runs)
**Assumptions:**
- Check 3 = patch-U + scored flags + `layernorm-sp-lend-experts` + `layernorm-sp-replicate-o-proj` +
  `mem-fraction-static` 0.77 (or 0.78), at 32 users.
- The fraction actually applied is the one asked for (see the duplicate-flag caveat in `u_review.md`).

**Reference points** (Batch 48 / 49, corrected for R's unpipelined later-turn batches):
- R: 29,000-29,550 tok/s/GPU, TTFT first 79.7-81.4 s;
- S2: about 30,000-30,800, TTFT first about 73.5-77.0 s, memory about -9.0..-9.8 GB.

**What U adds on top of S2** (E):
- o_proj reduce-scatter replaced by the all-to-all: -0.3..-0.4 ms per layer x 62 = -19..-25 ms per 16K chunk, so the
  first wave is **-2.7..-3.6 s**.
- Later-turn SP batches (about 6.1K rows): -0.2 ms per layer x 62 x about 40 = **-0.5 s**.
- The TP NCCL communicator now exists before timing (Batch 49 item 1): **-0.3..-2 s** on the first chunk, if that
  stall is real.
- The KV effect: at 0.78, about 0. At 0.77, 0..-0.7 s of later-turn spill (P = 32). If 0.73 is applied, -2..-5 s
  of spill and a cache-hit drop.

**Numbers:**

| Metric | U at 0.78 (0.77) | vs S2 (same night) |
|---|---|---|
| tok/s/GPU | **30,700-32,200** (central about 31,450) | **+2.4..+4.7%** (0.77: +1.9..+4.7%) |
| TTFT first p90 | **69-74 s** | -2.7..-5.0 s |
| TTFT later p90 | 1.25-1.45 s | about -0.05 s, or +0.05..+0.2 if KV spills |
| decode p50 | as S2 (decode untouched) | 0 |
| cache hit | 0.91-0.92 | 0..-0.01 (0.77: down to 0.89) |
| memory vs stock | **S2 + 5.5 GB at 0.77; S2 + 6.9 GB at 0.78**, i.e. -2.1..-2.9 (0.78) or -3.5..-4.3 (0.77) | gate +2.0 |
| startup | S2 + 1-3 s | o_proj gather, communicator creation, point-to-point connect |
| prefill KL / agreement | as S2 within noise (one GEMM over K = 8192 instead of a ring sum: same class of rounding difference) | |

**Readings and what they point to:**

| Reading (U vs S2, same night) | Cause | Next |
|---|---|---|
| TTFT first only -0..-1 s, tok/s within 1% | the all-to-all is slower than modelled (P = 16 and slow CTAs), or the o_proj GEMM lost its K = 8192 advantage | nsys on the rig is useless for NCCL; drop or revisit with CE |
| TTFT first -5 s or more | the o_proj gain plus the early communicator (Batch 49 item 1) | **apply the load-time warm-up to S2 / R too** (`b49/first_use_audit.md`) |
| cache hit < 0.90, TTFT later > 1.6 s, gain under 2% | **KV spill**: the duplicate flag kept 0.73, or P = 32 at 0.77 | check `serving_flags` in the JSON. Read P from the startup log: (U - S2 "avail mem" after capture) - 8.32 GB - about 0.3 = 7 x P x 12 MiB |
| over_stock_gb > +2 (fails the gate; the check still says "passed") | S2's own over-stock was above -4.9 (0.78) / -3.5 (0.77), or runtime buffers appeared after KV sizing | `over_stock_gb` of check 2 first; it decides |
| startup crash at load | the point-to-point connect or the o_proj gather (OOM is implausible: 8.3 GB + 0.27 GB transients against about 60 GB free at load) | the startup log names the call |
| prefill KL or agreement > S2 + 0.02 | an indexing bug, e.g. rank order of the full weight | rig negative control (wrong-rank-order) already queued |

## Job 3: PR-quality notes on the 5-file delta
**Validator (`layernorm_sp_hook.py`)**
- Today it refuses: no `--enable-layernorm-sp`; not Muse; not Marlin. **Add refusals for:**
  1. `--enable-deterministic-inference`: one GEMM over all ranks' inputs is not batch-invariant (cuBLAS picks the
     kernel by row count), against the deterministic path's offset-ordered all-reduce.
  2. **CPU offload** (`--cpu-offload-gb > 0`, offloaders): `_replicate_o_proj` all-gathers `o_proj.weight` with NCCL;
     a CPU-resident shard fails or stages.
  3. **LoRA** (`--enable-lora` / LoRA paths on o_proj): the full-weight GEMM skips the adapter.
  4. **DP attention / `attn_tp_size != tp_size`:** `o_proj` uses the `attn_tp` group (`parallel_group="attn_tp"`), but
     `_replicate_o_proj` and the exchange use `tp_group`. Equal on the judge (TP8, no DP attention). Use
     `o_proj.tp_group` or refuse.
  5. **Quantized o_proj** (an FP8 checkpoint): `torch.mm` on the raw weight would be wrong. Assert at load that
     `o_proj.weight.dtype` is bf16 / fp16 with an unquantized method, or refuse by quantization config.
  6. **Weight updates that bypass `post_load_weights`** (`load_format="direct"`, memory-saver release / resume of
     weights): the full weight goes stale. Document or refuse; reloads through `load_weights` recompute it (V: it
     ends in `post_load_weights`).
- Move `assert _sp_config.eager_collectives` (`sp_all_to_all_matmul`) into the validator's reasoning: Marlin implies
  `configure_sp(eager_collectives=True)`. Keep the assert as a guard.

**Help text (`fields/parallel.py`)**
- "1 / tp of a reduce-scatter's bytes" is true only when `num_heads x head_dim == hidden_size` (Muse: 8,192 = 8,192).
  Say "(heads x head_dim / tp) / hidden_size of the bytes, 1 / tp for Muse Spark".
- "hidden_size^2 x 2 bytes of weights per layer and rank": the same caveat. Write "hidden_size x num_heads x head_dim
  x 2 bytes". Also say it is allocated before the KV pool (raise `--mem-fraction-static` by about weights / total
  memory).

**`_replicate_o_proj` (muse_spark.py)**
- The probe uses `shard` from the last loop iteration for dtype / device. Fine with ≥ 1 layer, but fragile. Allocate
  it from `get_parallel().tp_group` and the device explicitly.
- Comment ("The first exchange with a peer sets up its point-to-point channels and their buffers: pay for that here,
  before the KV pool is sized."): accurate (V). Consider adding that it also creates the group's NCCL communicator
  (the all-gather above does).
- `o_proj_full_weight` is a plain attribute: not in `state_dict`, not moved by `.to()`. Fine for serving; say so in
  the comment at its declaration. If it is ever rebound while a graph captured the old one, the graph reads freed
  memory. Not reachable today (the SP path is eager on the judge).
- `permute(1, 0, 2).reshape(...).contiguous()`: `reshape` of a permuted tensor already copies, so `.contiguous()` is
  a no-op. Harmless.

**`sp_all_to_all_matmul` / `_all_to_all_matmul_into` (layernorm_sp.py)**
- Docstrings and the flat-view comment are good.
- The hidden copy in `features.reshape` (the transpose) deserves a one-line comment: "copies: [rows, tp x K] is the
  GEMM's A operand".

**Tests:** none in the tree. Add a 2- / 4-rank equivalence test of `sp_all_to_all_matmul` against the block-cyclic
reduce-scatter path, for parts 1 / 2 / 4 and a padded row count (derived property). Plus the docs row for the flag.

**Organisers' rule:** nothing workload-specific. It is a model-generic trade of weight memory for collective bytes,
behind a flag.
