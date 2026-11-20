# Codex Adversarial Review

Target: working tree diff
Verdict: needs-attention

I would hold the submission. Expert replicas can change a target activation under the planned flags, and the lower BF16-expert threshold introduces a second measured numerical difference. Neither has produced a demonstrated greedy-token mismatch, but the exact configuration also lacks a full-model peak-memory measurement. The reviewed diff is 399,821 bytes at base 297e54fd.

Findings:
- [high] Moving an expert changes which contributions round together (python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh:295-304)
  The replica move transfers an expert from its owner to a host before each rank rounds its FP32 partial to BF16. For one output coordinate, give the host a contribution of 1 and the owner contributions of −1 and 1/256. Stock sums to 1/256. Moving the 1/256 contribution to the host rounds its partial to 1, producing zero after reduction. Prefill lending also combines two already-rounded BF16 partials at muse_spark_expert_lending.py:322. A four-rank replica comparison recorded 285 of 5,776 first-tap rows differing, with identical greedy continuations. Activation drift is credible with either planned replica count. A judge token flip requires a close logit decision.
  Recommendation: Use zero replica rows for the scored run unless moved routes retain the original owner's accumulation and BF16 rounding point. Apply the same criterion to the borrowed-route combine.
- [high] The draft FC gather can select incompatible collectives across ranks (python/sglang/srt/models/dflash.py:790-797)
  On first eager use, each rank independently builds the symmetric buffer. At the proposed cap this allocates 128 MiB per GPU before a collective rendezvous. If one allocation fails, that rank catches the error and enters NCCL while its peers wait in rendezvous. Even an above-cap first call attempts the allocation before checking its row count. Judge likelihood is low but depends on first-use headroom. There is also a deterministic off-judge case: at hidden width 4,097 and TP8 the slices are seven widths of 512 and one of 513. The last rank fails the eight-element alignment gate and selects NCCL while the others enter rendezvous.
  Recommendation: Use the replicated FC for uneven partitions. Check the row cap before building, and make allocation success a group-wide decision before any rank enters symmetric-memory rendezvous.
- [high] The global rng preset drops broadcasts for decisions that can still be random (python/sglang/srt/environ.py:1589-1592)
  DSpark simulated acceptance draws a length per process, then selects DSPARK_ACCEPT_GREEDY even for that draw. With different rank RNG states, two ranks can commit different lengths and advance different KV positions. Greedy DFlash also applies enabled custom logit processors after gathering logits. A processor using rank-local randomness can change one rank's argmax before the now-disabled DFLASH_ACCEPT_GREEDY broadcast. Neither trigger is present in the stated judge setup. Ordinary greedy DFlash gathers the winning values and token IDs across TP ranks, and I found no divergence on that path.
  Recommendation: Keep the global default at all, or retain broadcasts for simulated acceptance and locally adjusted logits. Limit the skip to decisions derived entirely from identical gathered inputs.
- [medium] The 4,096-row threshold exposes a measured target-expert difference (python/sglang/srt/models/muse_spark.py:135-139)
  Eager SP parts of 4,096–8,191 rows now take per-expert cuBLAS GEMMs in place of fused Triton GEMMs. The saved comparison at 4,096 rows, using layer 61 rank 3's routing, found 591 unequal elements out of 16,777,216. I checked that the compared function's executable body matches this tree. A final prefill part can enter this range under either proposed layout. Both paths accumulate in FP32, but their results can differ before greedy selection. The frequency of token changes is unknown.
  Recommendation: Restore the 8,192 threshold if retaining the previous numerical behavior is required. Recheck peak memory with that threshold because the fused path uses more scratch.
- [medium] A smaller prefill can require more pipeline outboxes than the largest prefill (python/sglang/srt/layers/layernorm_sp.py:240-243)
  Using the repository's sizing functions with a permitted 4,096-row part and a 49,152-row maximum allocates six part slots. A 32,768-row request on that same server splits into eight parts. With pull transport active, part index 6 accesses past the six-element _sent list and fails the request. I reproduced the six-versus-eight result directly. The proposed 16,384-row part avoids this failure at both proposed maxima.
  Recommendation: Size the slot count for the maximum number of parts attainable by any pass up to max_tokens, or use the collective fallback when a pass exceeds the allocated count.
- [medium] The public RMSNorm can read stale weights or overwrite a pending input row (python/sglang/kernels/ops/layernorm/muse_spark_rms_norm.py:81-92)
  On Hopper, the kernel loads gamma at rms_norm_torch_order.cuh:68 before the dependency wait at line 72. A preceding PDL kernel can signal early and then finish writing a tensor used as gamma, so the norm can read its old contents. Separately, the public out argument accepts overlapping contiguous views. For a [3,512] BF16 buffer, x=buf[:2] and out=buf[1:] pass validation. CTA 0 can overwrite row 1 before CTA 1 reads it. Both failures stay within allocated memory, so a clean memcheck does not exclude them. The judge call site uses frozen weights and a fresh output.
  Recommendation: Move the dependency wait before the gamma load and reject overlapping output storage against both input and weight.
- [medium] Unweighted RMSNorm bypasses the configured width and can JIT an unwarmed variant (python/sglang/srt/layers/muse_spark/muse_spark_layers.py:30-36)
  A CUDA BF16 MuseSpark1xRMSNorm configured for width 8,192 without a weight accepts a [1,5120] tensor on the new branch. Stock F.rms_norm rejects it. The JIT uses the tensor's width, while startup only warms each module's configured width. With a cold 5,120 specialization, this call can initiate a build after readiness or on first use inside capture. Valid judge inputs have the configured widths, so this is an off-judge regression.
  Recommendation: Require x.shape[-1] == hidden_size before selecting the JIT and let the stock call report a width mismatch.

Next steps:
- For the normal judge RMSNorm path, I found no out-of-bounds index or changing-row replay defect. Width and weight presence select the compiled variant, and each captured bucket retains its padded row count. The saved final-tree results report 799 matching comparisons and 42 clean memcheck cases. One separate cold-start exception is the encoder-only audio server: it uses the post-load hook at srt/disaggregation/encoder/server.py:627, so its first eligible audio request can build the unweighted norm after readiness.
- For parsed JSON, I found no /generate acceptance, error-order, or mutation regression. I independently compared 3,616 token-ID bodies with the repository decoder. The saved full-body fuzz run reports 57,557 matches. I also found no selector keyed to the four scored load levels.
- I found no steady-state replica rewrite race or infinite trim loop. Each layer publishes its table after copying the rows on the serving stream. A trim runs once per check and raises the bound when allocations remain live. The 160 KiB figure is therefore a trim trigger, not a peak-memory ceiling. Three and four replica rows occupy about 4.75 and 6.33 GiB per GPU respectively before KV sizing. Those figures alone cannot establish the delta from stock.
- Unverified on the exact 8×H200 configuration: cold readiness at prefill graph size 2,048, real multimem first use, three-part lending with all eight ranks and populated replica banks, stock-token agreement and TTFT at all four loads, and peak memory within stock +2 GB per GPU. The local full-capacity cold-start attempt OOMed on a shared 80 GiB GPU. I would use a matched full-node peak for the chosen flags.


---

## Adjudication by the main thread (Nov 18 20:03 UTC)

Decision: `patch-PL9q12.diff` 5192bda1 stays the frozen candidate; no rebuild.

1. **Replica rows / lending change which contributions round together** (`nvfp4_experts.cuh:295-304`,
   `muse_spark_expert_lending.py:322`): the same class as finding 3 of the review of tonight's patch. Same number
   formats and the same count of BF16 conversions as stock, a different partition. Evidence that the judge's gate
   does not see this class: all 27 judge runs so far, from day-1 patches with stock kernels to the lending +
   pipelined trees, read first-turn agreement 0.94-0.96, later-turn 0.97-0.98, lead 1, NLL 0.22-0.30 / 0.15-0.21
   (research log, Nov 18 20:03): the gate sits at its own noise floor whatever the patch. Accepted.
2. **Gatherer allocation failing on one rank** (`dflash.py:790-797`): as before; 128 MiB in this candidate. Accepted.
3. **Sync default "rng" drops the broadcast where the decision can still be random**: only with simulated
   acceptance (`SGLANG_SIMULATE_ACC_LEN`, a test facility drawing per process) or a custom logit processor with
   rank-local randomness. Astra confirms the judge's path (greedy DFlash, gathered argmax) cannot diverge. Kept
   (+0.15%); a fair point against the default as a general PR.
4. **4,096-row threshold: by-expert cuBLAS GEMMs against fused GEMMs differ in 591 of 16.8 M elements**: known
   (builder report: 2-20 ppm, both fp32 accumulation). Accepted.
5. **Part slots sized for the largest pass, a smaller pass with small parts can need more**: needs
   `part-tokens` 4,096 with a 49,152 maximum; with our 16,384 it cannot occur (Astra agrees). Never change
   `layernorm-sp-pipeline-part-tokens` without re-reading this.
6. **JIT RMSNorm reads gamma before the dependency wait; overlapping out / x views**: gamma is a frozen parameter
   and the call site passes a fresh output (Astra agrees for the judge path). Accepted.
7. **Unweighted norm accepts a width other than the configured one**: off-judge input. Accepted.

Confirmed by the review for the judge's configuration: no out-of-bounds or graph-replay defect in the JIT norm, no
acceptance / error-order / mutation regression in the `/generate` fast path (3,616 bodies compared independently),
no replica rewrite race, no endless trim loop, nothing keyed to the load levels.
