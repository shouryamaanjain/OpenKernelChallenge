# Batch 76 job 3: `--swa-full-tokens-ratio` 0.10 instead of 0.15 for one more replica row on Nov 19 (o_proj + T)?

V = verified in snap-X13 / logs; M = measured; E = estimate.

## What 0.10 buys (V arithmetic)

**Per full-pool token per rank:**
- KV = full 4,096 + SWA 11,776 × ratio + draft 2,563 B: 8,425 B at 0.15, 7,836.6 B at 0.10.
- The SWA pool is ratio × full pool (judge log: 3,497,102 full → 524,565 SWA at 0.15, V).
- Going 0.15 → 0.10 frees 588.8 B per full token. At a 2.87M pool that is 1.57 GiB: almost exactly one replica row
  (1.581 GiB), or +0.21M full tokens at 0.10.

**Same memory, three ways to use it:**

| Setting | Full pool | SWA slots |
|---|---|---|
| o_proj + R = 2 at 0.805, ratio 0.15 | 2.87M | 430K |
| o_proj + R = 3 at 0.805, ratio 0.10 | 2.86M | 286K |
| o_proj + R = 2 at 0.805, ratio 0.10 | 3.08M | 308K |

**SWA slots for full pools of 2.6-3.1M:**

| Ratio | SWA slots |
|---|---|
| 0.10 | 260-310K |
| 0.15 | 390-465K |

## SWA demand at the judge's 32-user rung (V mechanisms, E sizes)

**Live conversations' windows.** Each of the 32 conversations keeps its last window in the SWA pool: 2,047 keys + up
to 128 tokens of eviction lag (`SGLANG_SWA_EVICTION_INTERVAL` = 128, `_swa_eviction_trigger`) + 8 verify tokens,
about 2.2K. That is **about 70K** in all.
- Running conversations hold it locked.
- Conversations idle between turns hold it in the tree, evictable under pressure.

**The request mid chunked prefill holds SWA for its whole prefilled prompt.**
- Muse's environment defaults set `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=False` (startup log), and
  `maybe_evict_swa` does not window-evict extends on a prefix-sharing cache.
- First turns are 74,160 tokens, so **up to about 74K plus the in-flight 16K chunk**.
- Only one request is mid chunked prefill at a time (one `chunked_req`).

**Later turns in a prefill batch:** their new tokens until their prefill ends. At most about 16K per batch, which
overlaps the mid-prefill term above. The DFlash draft's KV is in its own per-token pool, not the SWA pool.

**Peak about 160K, at most about 190K.** Earlier rungs' finished conversations are evictable. b56 / the Nov 12 notes
give the same 160K.

**Margins:**

| Ratio | Peak 160K | Worst case 190K |
|---|---|---|
| 0.15 (390-465K slots) | 2.4-2.9× | 2.0-2.4× |
| 0.10 (260-310K slots) | 1.6-1.9× | 1.35-1.6× |

**What T changes.** Under SWA pressure the tree tombstones the SWA of unlocked nodes.
- With the host tier, an idle conversation's window can come back from the SWA host pool (24.1 GB per rank).
- With T it is gone, and that conversation's next turn loses its prefix match: a re-prefill of up to about 86K
  tokens, about 3.2 s of node time.
- So with T, SWA pressure costs re-prefills before it costs anything else. The margin matters more, not less.

## When SWA runs out (V in this tree, M on the rig)

**Code path:** the decode step's capacity check is the allocator's `check_decode_capacity`.
- When it fails, `retract_decode` (`schedule_batch.py` L3451-3540) re-queues requests.
- Their KV is freed and recomputed later. Outside PD-disaggregation, `release_req` reports a backup, so retracted
  requests resume.
- When even one request cannot fit, it is **aborted**: "Out of memory even after retracting all other requests in the
  decode batch. Aborting the last request."

**Seen on the rig on Nov 12** (`rig/logs/f3-ratio002.log`, ratio 0.02 with 30K prompts):
- "KV cache pool is full. Retract requests" storms;
- `retract_decode: aborted last request ... due to OOM`;
- clients got truncated replies (1-37 tokens instead of 220).

**On the judge:** that fails the short-output gate ("every request returns exactly the tokens it asks for") and the
TTFT gate. So the Nov 12 note holds in this tree, more precisely: **retraction storms, then aborts with truncated
replies, not queueing.**

## Is it worth it?

**Gain from R = 2 → 3 with o_proj (E):**
- Planner study (`research/b74/planner`): the busiest-rank experts per decode step drop 4.5 / 3.6 / 2.7 / 2.2% at
  1 / 4 / 16 / 32 requests.
- Weighted by each load's decode share (66 / 40 / 23 / 17%) and the MoE share of a decode step (about half): about
  +1.5 / +0.7 / +0.3 / +0.2% per load.
- **About +0.4-0.7% score.** E69's +0.45% per row is consistent.

**The alternative use of the same 1.57 GiB:** +0.21M pool tokens. Worth nothing while the pool holds the 2.75M working
set (2.87M at R = 2); it is insurance only.

**Cost:**
- the SWA margin drops from 2.0-2.9× to 1.35-1.9×;
- the failure is non-graceful (aborts, truncated replies, gate failures) and would surface only in the 32-user check
  or the scored run;
- with T, before that point it surfaces as lost prefixes (re-prefills of about 3.2 s each).

**Recommendation: keep 0.15 for Nov 19** (o_proj + R = 2 at 0.805, T).
- The demand estimate says 0.10 still fits with at least 1.35×, so the trade is not unsafe on paper.
- But the peak term is the one we have never measured on the judge: one 74K prompt mid-prefill + 32 windows, under the
  judge's arrival pattern.
- A +0.4-0.7% gain does not justify a non-graceful failure mode on the day the o_proj (+1.5-2%) is being scored.

**If the rig run is done, measure the margin rather than the throughput:**
- the 16-user shape run with `NO_HICACHE=1 --swa-full-tokens-ratio 0.10`;
- KV sized so that SWA slots = 1.35 × the rung's demand: 16 × 2.2K windows + 4K first turn + 16K chunk ≈ 56K → SWA
  ≈ 75K → KV ≈ 750K;
- pass if there are zero retractions, zero aborts, and no later turn with cached < 90% of the previous prompt + reply
  (`research/b76/audit_run.py` prints all three);
- then repeat at 1.2× to see where it breaks.
