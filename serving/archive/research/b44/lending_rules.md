# Per-pass expert lending under the track rules (Batch 44, job 3)

**Rule texts** (quoted in `research/intel.md` E16-0 and `serving/RULES.md:24-38`):
- lossless: "no lower precision, approximations or skipped work beyond what stock SGLang does";
- outputs agree with stock;
- at most +2 GB per GPU at peak;
- "nothing special-cased to the challenge's workload or load levels, and nothing that breaks other models or GPUs";
- no "work outside the timed calls, cache or replay outputs";
- the model stays the model: 8 routed experts per token, every norm.

**Verdict: it fits the rules if six points hold.** Each is a condition the implementation must meet, not a judgement
call.

## 1. Lossless: holds, but it is "different grouping", not "bit-identical"
**No route is skipped, every route runs the same per-route arithmetic** (the same packed NVFP4 weights, the same
kernel, the same post-expert norm per route), and the model is unchanged (8 experts per token).

**One thing changes: how a token's sum is grouped.** Today a token's local routes are summed in one fp32 combine and
rounded once to bf16; the reduce-scatter then adds the 8 ranks' bf16 partials.

With lending:
- a token routed to a lent expert has that route on another rank;
- its owner's partial and the borrower's partial are rounded separately;
- plus, if the two outputs are added as a separate pass, one more bf16 rounding of the sum.

That is the same precision class as stock's own TP reduction (bf16 partials summed across ranks). It is not lower
precision and not an approximation, the same argument that covers SP's ring order and the block-cyclic layout.

**Two conditions:**
- **Keep the per-route math in the same kernel and precision.** No reduced-precision copy of the lent weights: the
  index-select must copy the packed bytes and scales exactly.
- **Prefer the accumulate-into-output combine** (`round(out_main + borrowed_fp32)`) over a bf16 add of two bf16
  outputs. That is one rounding fewer.

**Agreement:** outputs differ from no-lending in rounding, and the difference depends on the batch, so the agreement
gate is the test. Expect the same order as SP's changes (Batch 40: 0.94 / 0.97 against bounds 0.85 / 0.92).

## 2. Special-casing the workload: holds if three things are true
**(a) The decision uses only the pass's own routing counts.** It is a deterministic integer rule with nothing fitted
to recorded prompts and no per-layer tables.
- S, G and the penalty are generic knobs.
- Recordings of this workload chose the defaults. That is ordinary tuning, but say so in the PR, and show the
  uniform-routing and one-hot results: no harm, no loans when balanced.

**(b) The on/off threshold is a cost formula, not a number that matches the judge's chunks.**
- Break-even T = (transfer + overhead) / (ratio reduction x ns per route). That is about 9,600 / 5,000 / 1,600 rows
  depending on the transfer overlap (`lending_cost.md`).
- A hard-coded "16384" or "8624" would read as load-level special-casing. A threshold derived from measured kernel
  costs, exposed as a flag with an "auto" default, would not.

**(c) Eligibility is gated by what the mechanism needs, not by layer index or model name strings:**
- the layer's experts are packed NVFP4 / Marlin-family with the route-row call;
- every rank holds the gathered `[T, 8]` routes (SP-gathered experts);
- the forward is eager.

"Layers 1-60" in the study is just the packed layers of this checkpoint, where layers 0 and 61 are BF16. The code
should key on the layer's expert format.

## 3. Work outside the timed calls: none
- Everything happens inside each forward: counts, plan, copy, transfer, second call.
- The only load-time work is replicating the 256 experts' per-expert global scales (a few KB). That is model
  preparation like any `process_weights_after_loading`, not a cache of outputs or of anything derived from requests.
- Nothing is precomputed from prompts. Nothing persists across passes: the plan is recomputed from each pass's counts.

## 4. Memory: fits, and must be allocated at startup
**Scratch per GPU:**

| Configuration | Borrowed table | Send buffer | Total |
|---|---|---|---|
| S = 1 with an all-gather | 8 x 28.3 MB = 226 MB | 28.3 MB | about 255 MB |
| S = 2 with an all-gather | 453 MB | 2 x 28.3 MB | about 510 MB |
| H1 with point-to-point pulls | one 28.3 MB slot | none | about 28 MB |

- Replicated scales: KB.
- NCCL's all-gather of 226 MB uses the existing communicator, so no new buffers. A new point-to-point pattern would
  connect lazily, like the B2 all-to-all; warm it at load.
- **Against the gate:** today -9.3 GB vs stock (B2 at 0.79 would be about -0.9). Either way +0.26-0.5 GB fits under
  +2 GB.
- **Condition:** allocate the table and send buffer at startup, before the KV pool is sized, or inside the existing
  expert workspace. Then they are part of the static budget, not a runtime spike after the pool fills the GPU.

## 5. Other models, GPUs, modes: gate it
| Mode | What to do |
|---|---|
| Deterministic inference (`--enable-deterministic-inference`) | **Turn it off.** The plan depends on the batch's routing, so a token's summation grouping would depend on the other requests: not batch-invariant. |
| CUDA-graph-captured SP forwards | Off (eager only, as designed). The plan's data-dependent work cannot live in a static graph. |
| A2A expert backends, MegaMoE, attention DP, LoRA on experts, expert offload / paging | Reject at startup. These are paths where a rank does not hold all routes, or the experts are not the packed tensors being copied. |
| Other GPUs | The transfer is NCCL or peer copies, the kernel is the existing JIT experts kernel: nothing Hopper-specific beyond what the experts kernel already requires. |

## 6. Rebalancer and redundant experts
**The plan's home map must be the physical placement**, not `id / 32`:
- After an EPLB rebalance, logical expert e lives in some physical slot. Counts must be per **physical** expert (what
  the route-row call already consumes after `logical_to_physical`), and home = physical slot / 32.
- With redundant experts, a logical expert has several physical copies and routes are already dispatched to one of
  them. Lending works on physical copies unchanged.
- The test vectors assume trivial placement; the GPU routine should take the per-rank slot table as an input.

**Lending and the rebalancer are complementary.**
- The rebalancer fixes systematic imbalance once; lending fixes what is left per pass, which is prompt-specific
  (1.37-1.44 left after one early move).
- The expert-distribution recorder counts routes from `topk_ids` and is unaffected by who computes a route, so the
  rebalancer's statistics do not change.

## How a maintainer would want it gated
**Flags:**
- `--moe-expert-lending-max-loans {0,1,2}`, **default 0 (off)**: loans per rank per layer. S = 1 to start.
- `--moe-expert-lending-min-tokens auto|N`: `auto` = the break-even formula from measured costs, documented in the
  help.

**Valid only with** `--enable-layernorm-sp` and Marlin-family packed experts on an SP-gathered pass.

**Rejected with:** deterministic inference, attention DP, A2A / MegaMoE expert backends, LoRA. Off inside graph
capture.

**Docs:** a row for each flag (CPU CI checks server-args docs coverage, the Batch 34 failure).

**Tests:**
- the plan's integer rule against these vectors (`plan/vectors_exact_S1H1.npz`);
- a 4-rank equivalence test (outputs within tolerance of no-lending, routes conserved);
- the "never busier" property on adversarial counts.
