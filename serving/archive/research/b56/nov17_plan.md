# Batch 56 job 3: Nov 17 check plan: the shelf, the gates and the pairing of ideas

**The Nov 16 checks:**
- check 1: patch-R;
- check 2: S2 + lending;
- check 3: U.

**Shelf:**

| Name | Contents | Prediction | State |
|---|---|---|---|
| R | | | |
| S2 | | | |
| U | S2 + replicated o_proj, at 0.78 | | |
| V3 | S2 + lending v2 + floor 5,120 + early routes gather | about +1..+2.5% over S2 at 32 users (E) | |
| W | U + V3 | | **must be built and validated**: the 16K real-like trio, the distinct-scales check, soak, memory |
| T | flag `--no enable-hierarchical-cache` (+ drop `--hicache-size`) | +0.6..+1.5% (E; job 1) | needs the rig A/B (`b56/hicache_ab.sh`) to pass first |
| D16 | `--min-free-slots-delay 16` | +0.5% (S), below one check's resolution | |
| RB | the rebalancer (only without lending) | | |

**Trees and flags by the Nov 16 outcome:**
- W runs with U's flags (0.78, lending, replicated o_proj); V3 with S2's flags.
- A check wins at ≥ +0.7% over its comparison with the gates passed.
- If B2 lost only to memory or KV, U runs at the corrected fraction of `research/b51/decision_kit.md` (0.77 or 0.79,
  by its formula).
- Against inert lending or a failing overlap, V3's early gather and sync-free counts target the overlap's host bubble,
  and its floor and 8 loans target the inert case. B2 without lending is the U tree with
  `--layernorm-sp-replicate-o-proj` only, at 0.78.
- If lending is broken (stall, numerics or crash), none of the lending trees until the cause is reproduced on the rig.
- Every shelf tree carries pipelining. If pipelining regresses, the trees need builds on patch-N (N + lending v2,
  N + B2).

**Gates, on every check (decision kit):**
- `over_stock_gb` ≤ +1.5 (W at 0.78: about U - 0.5 GB);
- TTFT later ≤ 2 x stock;
- agreement / KL as on Nov 16;
- **for T:** `cache_hit` ≥ 0.92, and in the startup log no host pool line and `max_total_num_tokens` ≥ 2.8M.

## Why this pairing
**Checks 1 and 2 each carry one idea on top of the night's winner.**
- One is a kernel / lending change (W or V3), the other a flag (T).
- Both are compared against the same Nov 16 configuration, measured the night before on the same node type.
- Cross-day noise is about ±1% (ours ±0.7%, stock ±0.4%).
- So a ≥ 1.5% difference is real, and 0.5-1.5% needs TTFT first as a second witness:
  - W should cut TTFT first by about 1-2 s;
  - T by about 1-1.5 s.

**D16 is measured bundled with another change.**
- Its expected +0.5% cannot be resolved by any single check.
- It rides along in check 3 with an already-measured winner (W, or U + T).
- A bad surprise (< -1% against that winner's own check) would still show.

**T and W/V3 go in separate checks, not bundled,** because T alone is the cheapest win to establish (flag-only, no
build) and W/V3 the largest.

## Rig work that this plan needs
1. **Build W** (= U + V3) and run the V3 chain on it:
   - 16K real-like trio;
   - distinct-scales `lending_scales_check.sh`;
   - soak;
   - memory at 0.78.
2. **`b56/hicache_ab.sh <W or U> "on off"`** (about 35 min). T goes in only if `off` passes (job 1 table).
3. **Optional: `run_interval_ab.sh`-style requests per batch at N 12 vs 16** on the U / W tree (Batch 55 job 3), so
   D16's ride-along is informed.
