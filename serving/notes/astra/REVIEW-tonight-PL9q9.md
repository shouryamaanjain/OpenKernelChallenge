# Codex Adversarial Review

Target: working tree diff
Verdict: needs-attention

Hold submission. Expert lending and fused verify attention both change rounding on ordinary execution paths beyond the permitted FP32 summation-order changes. The strongest hang risk is a rank-local DFlash allocation failure that sends peers into different collectives. I found no unread-slot overwrite in the healthy three-part schedule, but reproduced a worker hang unique to starting three parts.

Findings:
- [high] One failed 768 MiB DFlash allocation can strand all eight ranks (python/sglang/srt/models/dflash.py:792-795)
  The new projection gatherer lazily requests 49,152 × 8,192 BF16 elements per rank. If seven allocations succeed and one fails, the seven enter the symmetric-memory rendezvous. The failed rank catches the exception, caches the NCCL fallback, and enters a collective the seven will never join. The IPC peer timeout does not cover this path. The rig log records this exact split with four ranks sharing one GPU. Judge likelihood is low with available headroom, but one asymmetric allocation failure stalls the run.
  Recommendation: Use the ordinary TP gather for this projection, or agree on allocation success over the TP CPU group before any rank enters the symmetric-memory rendezvous.
- [high] A split failure on one rank selects an incompatible exchange schedule (python/sglang/srt/models/muse_spark.py:1656-1662)
  split_extend_batch allocates CUDA metadata for each child. If rank 3 fails while allocating the third child's sequence lengths, this broad catch returns None on rank 3 alone. It runs the 49,152-row pass and issues a whole-pass collective while the other ranks publish part 0 and wait for rank 3's IPC event. Neither operation has a matching peer. Judge likelihood is low because the metadata is small, but the fallback makes the mismatch deterministic after a rank-local failure.
  Recommendation: Allow local fallback only for deterministic unsupported batch fields. Propagate CUDA and allocation failures, or agree across all eight ranks before choosing the unsplit path.
- [high] Expert lending changes where a token's expert sum rounds to BF16 (python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py:315-344)
  The donor and borrower each emit a BF16 subtotal before the TP reduction. Consider one output channel with three expert contributions on the same stock owner of 1, 1/512 and −1, and zero contribution elsewhere. Stock sums them in FP32 and emits 1/512. Lending the −1 route makes the donor round 1 + 1/512 to 1, yielding a final zero. All three inputs are exactly representable in BF16. Loans are exercised on long prefills, so exposure is likely at the stated part size. A greedy-token change depends on the logit margin.
  Recommendation: Drop --layernorm-sp-lend-experts for submission unless lent routes rejoin the original owner's FP32 sum before its stock BF16 conversion.
- [high] Verify attention quantizes probabilities against a different maximum from stock FA3 (python/sglang/kernels/jit/csrc/muse_spark/verify_attention.cuh:1651-1678)
  lean8s rounds probabilities to E4M3 against each 32-key group's maximum, then rescales the rounded values in FP32. Stock Hopper FA3 takes the maximum across a larger KV tile before converting to E4M3. For 64 cached keys and the first verify query, give the first 32 keys scaled score 0 and value 1 in one channel, and the remaining 33 visible keys score 1 and value 0. Stock rounds 256/e to 96. lean8s rounds 256 and rescales it afterward. The resulting pre-gate BF16 values are 0.267578125 and 0.263671875 respectively. The one-request trace exercises lean8s, so low-load exposure is likely.
  Recommendation: Use stock FA3 for the affected verify plan unless the fused kernel matches stock's maximum scope at the E4M3 conversion.
- [medium] Failure to start the second worker leaves the first worker blocked (python/sglang/srt/layers/layernorm_sp_pipeline.py:142-146)
  With three parts, worker 1 can already be waiting on its semaphore when worker 2's Thread.start() raises. Part 0 never runs, no failure is published to worker 1, and nobody releases its semaphore. I reproduced the stranded worker by injecting failure on the second start with CUDA mocked. Two parts have no previously started worker at this failure point. Judge likelihood is very low unless a rank hits a host thread or memory limit.
  Recommendation: On startup failure, set the pipeline failure, release and join every worker that successfully started, then propagate the exception.

Next steps:
- I found no branch keyed directly to the four judged user counts or to prompt contents under these flags. The optional first-pass expert replica table is disabled. Host-side schedule checks across alternating two- and three-part passes found no stale slot generation or layer-order inversion.
- For the peak-memory check, include full 49,152-row passes and 36,864–40,959-row passes, where the third part can take the higher-scratch BF16 expert path. Each GPU has 1.875 GiB of IPC outboxes, 0.625 GiB more than with two parts. The full-pass hidden and tap outputs together occupy another 4.5 GiB. The lower static pool fraction offsets some allocations, so these sizes alone cannot establish the stock-relative peak.
- Unverified without eight H200s: device-side IPC event completion and slot reuse under sustained rank skew, final greedy-token agreement at all four loads, and whether peak GPU memory stays within stock +2 GB on every rank.


---

## Adjudication by the main thread (Nov 18 19:53 UTC)

Decision: PL9q9 + layout D stays (checks at 1 / 4 / 32 users).

1. **768 MiB gatherer allocation failing on one rank** (`dflash.py:792-795`): known and listed in the audits
   ("a per-rank allocation failure mid-serve"). On the judge each rank has its own 141 GB card: static 0.725 leaves
   ~39 GB, the pass bound is 224 KiB x 49,152 = 10.5 GiB, so about 25 GB is free when the buffer is built; the same
   mechanism at 512 MiB ran on Nov 17 and 18. The rig's record of the split is four ranks on one full card. The Nov 20
   candidate caps the buffer at 128 MiB. Accepted.
2. **A rank-local failure in `split_extend_batch` picks the unsplit path on that rank only** (`muse_spark.py:1656-1662`):
   needs a CUDA allocation of a few bytes of metadata to fail on one rank, i.e. a rank that is already out of memory.
   Accepted. Worth a narrower `except` if bytes ever allow.
3. **Lending moves a route's contribution into another rank's fp32 subtotal before the BF16 conversion**: true and
   known since Nov 15 (same number of BF16 conversions, same precision, a different partition of the sum; any expert
   placement does the same, and stock's own EP placement is not canonical). Not lower precision, not an approximation,
   not skipped work. Four judge runs with lending passed the correctness gate. Accepted.
4. **Verify attention scales probabilities to E4M3 per 32-key group, stock FA3 per KV tile**: true. Same number format
   (E4M3) and the same per-element relative error bound; fewer underflows (in Astra's first example ours is the more
   accurate one: stock rounds 256/e to 96, ours keeps 256 and rescales in fp32). CORRECTED 20:12 after Astra's
   phase-2 counter-example (tile maximum 1, group maximum 3/4, weight 1/2: stock holds 128 exactly, ours rounds
   256 x 2/3 to 176 and recovers 132): it is NOT element-wise at least as accurate, only the same precision class. In the patch since Nov 15, valid on the judge.
   Accepted under "no lower precision ... beyond what stock does". It is NOT bit-identical to stock, and nothing in
   our validation ever claimed it was (our bit-for-bit pairs are between our own trees).
5. **`Thread.start()` failing for the second worker of a three-part pass strands the first** (`layernorm_sp_pipeline.py:142-146`):
   needs a host thread / memory limit failure. Accepted.

What the review adds: no stale slot generation and no layer-order inversion across alternating two- and three-part
passes (host-side schedule checks), no branch keyed to user counts or prompt contents. Its memory note (1.875 GiB of
outboxes with three parts, 0.625 more than with two; passes of 36,864-40,959 rows put a short third part on the
fused BF16 path) is inside the predicted band: a short third part saves about as much in hidden / tap rows
(~91 KiB a row) as the fused path adds.
