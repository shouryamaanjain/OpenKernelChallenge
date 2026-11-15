# F2 (attention all-reduce fused with the attention boundary): not drafted (Batch 42, job 3)

**Verdict: too risky for what it can win in one judge check, so no draft.**

Re-reading the all-reduce dispatch changed the picture from Batch 40: the fusion I described there covers only the
1-request load on the judge.

## What the stock decode path does on the judge (V, wt-b)
**The call:** o_proj is `RowParallelLinear(reduce_results=True)` (`models/muse_spark.py:335-339`), so
`tensor_model_parallel_all_reduce` goes to `CustomAllReduceV2.custom_all_reduce` (`parallel_state.py:750-752`).
- The algorithm is picked by size and by capture state (`custom_all_reduce_v2.py:385-399`). Decode runs inside CUDA
  graphs, so the **graph** row applies.
- The table for SM90 at TP8 (`configs/custom_all_reduce_v2.py:264-311`, "tuned on H200"):
  `graph=(128 KB 1-shot push, 128 KB 1-shot pull, 32 MB 2-shot pull, multicast 2-shot pull for 512 KB..128 MB)`.

**The attention all-reduce is [T, 8192] bf16, with T = 8 x requests:**

| Requests | T | Size | Stock algorithm |
|---|---|---|---|
| 1 | 8 | 128 KB | **1-shot push**: P2P stores to every peer, then a local Lamport poll and a rank-order fp32 sum (`custom_all_reduce.cuh:140-209`) |
| 2 | 16 | 256 KB | 2-shot pull |
| 4 | 32 | 512 KB | **multicast 2-shot pull**: multimem reduce-scatter + gather |
| 16 / 32 | 128 / 256 | 2 / 4 MB | multicast 2-shot pull |

**So the fusion I sketched in Batch 40 ("AR v2 one-shot push + `norm_residual` row math") only applies at 1 request.**
My Batch 40 line "restrict it to the one-shot-push range, 8-32 rows" was wrong: at TP8 the one-shot range ends at 8
rows.

## What each variant would win, and what it would risk
**1-request-only F2** (the one-shot push twin of `all_gather_norm_residual`):
- **Gain:** about 3-4 us per layer, i.e. about -0.2 ms per step at 1 user (E). Decode is about 56% of 1-user time and a
  1-user step is about 13-15 ms, so about +0.8% 1-user throughput, about **+0.1% score** (1 user weighs +0.41% per +3%,
  Batch 37).
- **Risk:** a new collective protocol on the judge only. It must:
  - reuse the push plane's epoch / counter state exactly as the stock kernel does, including flipping the counters of
    every block of the stock grid, not just the T CTAs that do the row math;
  - take the fused path on every rank or on none;
  - keep the same 256-thread row mapping as the boundary kernel for bit-identity.
- **Failure modes:**
  - a mismatch spins forever in the Lamport poll: a hung check;
  - an epoch desync corrupts the *next* layer's all-reduce silently.
- **Testing:** on this box the one-shot push may run across the rig's 4 processes on one GPU (P2P stores through IPC
  on one device), so a functional test is possible. Timing is not.

**4-32-request F2** (where the decode volume is):
- It would fuse the **multicast** 2-shot all-reduce (reduce-scatter by `multimem.ld_reduce`, then a multimem gather)
  with the boundary. That is a reduce-scatter in front of the existing `all_gather_norm_residual`.
- **Gain:** perhaps 3-4 us per layer at every load from 4 users up, the +0.5..+0.65% Batch 40 quoted.
- **Testing:** multimem cannot run on one GPU, so even the protocol cannot be tested here. Every hang or desync would
  first show up on the judge.
- That is not a one-check item. It needs rig-impossible validation, so it fails the frugal-judge rule.

## Recommendation
- Do not test F2 on the judge now.
- F1 (pre-expert norm, bit-identical, locally provable) and per-part attention (`b41/attn`, if `bench_fa3.py` shows
  part-calls bit-identical) are the better decode / prefill items.
- If decode glue is revisited later, the right F2 is the multicast variant for 4+ users. Start from
  `jit/csrc/muse_spark/all_gather_norm_residual.cuh`, which already does the gather + boundary half with the same
  push-plane counters, and add the reduce-scatter half from the multicast 2-shot kernel.
- Treat it as a multi-day item with an 8-GPU-only test.
- The existing generic `fused_allreduce_rmsnorm` / `custom_fused_ar_rms` hooks (`parallel_state.py:812-833`) are not
  a shortcut:
  - they are "ROCm/HIP only" (their docstring);
  - they do add + RMSNorm only, which cannot express Muse's post-norm + gated residual + pre-norm (+ fp32 router
    input).
