# Batch 64: reading `rig/logs/cta-spread.out` (the combine is not waiting for other CTAs)

**Data (M; one-launch calls, wt-j instrumented):**

| | 16K tokens (14,816 rows mean) | 8K tokens (8,192 rows) |
|---|---|---|
| consumer loops end: first / median / last CTA | 2,744 / 2,773 / 2,799 us (spread 55 us) | 1,724 / 1,739 / 1,758 us (spread 34 us) |
| one CTA's combine: median / longest | 207 / 248 us | 118 / 146 us |
| last combine ends after the last consumer loop | 217 us | 129 us |

**Reading:**
- **All CTAs finish their W2 work within 34-55 us of each other.** After the last one, every z row exists. Yet the
  combines run on for another 129-217 us.
- So at most about a quarter of the combine can be polling for other CTAs' rows. The rest is the combine's own
  per-token work.
- **The schedule's balance and the dynamic pool are not the lever.**

**Throughput, by Little's law (E):**
- A routed token moves about 19 KB per CTA: about 1.4 routes × 8 KB of z, plus the 8 KB out row. All 132 CTAs
  together move about 2.5 MB per "token step", which needs 0.75 us at HBM speed. Measured: about 1.7-2.3 us.
- With one token in flight per CTA, about 1.45 MB is in flight device-wide. Over a ~1 us round trip that gives about
  1.4 TB/s, roughly 40% of peak, which is what the combine achieves.
- Your far-L2 prefetch changing nothing says the round trip that matters is not the DRAM fetch of z. It is the
  per-token chain itself: wait for staged z, poll check, warp reduce, the cross-warp `bar.sync 1`, the `S.cred`
  reads, the coefficient, the weighted sum, the store, then staging of the next token.

**Consequences for Batch 63's fixes:**
- **#1, the route-less fast path:** still valid. Your fit says each route-less token costs about 0.6 us per CTA, so it
  saves about 0.6 us × (23-63% of the CTA's 62-124 tokens), i.e. about 19-47 us per launch.
- **#2, a warp per token with no barrier:** still the structural fix. It does not depend on DRAM latency. It puts 8
  independent per-token chains in flight per CTA, so whatever the chain's latency is (barrier, shared memory, L2),
  8 overlap. Your concern ("if the time is waiting for other CTAs, #2 gains little") is answered by this file: the time
  is not waiting.

**Before building #2, a 5-minute check:**
- `ncu --set full --import-source yes --kernel-name moe_kernel` on one 16K call of scratch-phase-new, built with
  `-lineinfo`.
- In the source view of `combine()`, read the warp stall reasons:
  - `barrier` large: the cross-warp `bar.sync` dominates; #2 removes it.
  - `long_scoreboard` on the staged / `__ldg` loads: latency; #2 overlaps it.
  - `short_scoreboard` / `mio_throttle`: shared-memory traffic of the staging; #2 avoids staging.
