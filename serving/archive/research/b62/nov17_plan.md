# Batch 62 job 2: the Nov 17 plan, refreshed (replaces `b56/nov17_plan.md`): shelf, gates and pairing

**Track:**
- the track ends **Nov 20 07:59 UTC**;
- each day: 1 scored run and 3 checks.

## Shelf

| Name | Contents | Size | Predicted vs parent (32 users, E) | State |
|---|---|---|---|---|
| R | pipelining | | measured tonight | ready |
| S2 | R + lending v1 | | tonight | ready |
| U | S2 + replicated o_proj, 0.78 | | tonight | ready |
| **V4** | S2 + lending v2 + pull behind the gather + warm-up | 394,139 | +1..+2.5% over S2 | validated |
| **W2** | U + V4's contents + diet a / c / c3 / c4 | 396,132 | U × 1.008..1.018 | chain running (step 1 = U1's numbers) |
| **W3** | W2 + one-launch layout (+ R2) + item b | 378,657 (`b61/diet/wt-i+routes+b.diff`) | +1.1..+2.8% over W2 (b60; about -7% of the expert stage per the noise correction, pending `launch-size-ab`) | **needs:** tree compare, route-table check, lending ops / values / scales checks, memcheck, server soak, 16K real-like trio. **Never with the EPLB flag array** (b removes the rebalancer) |
| **V5** | V4 + one-launch layout + diet a / c / c2 / c3 / c4 (no b: keeps the rebalancer) | 396,188 | +1..+2.5% over V4 (when B2 does not work) | same chain as W3 |
| **UL** | U + one-launch layout (trimmed), no diet needed: the B2-without-lending layout tree | 398,477 (computed; `b62/size.md`) | as V5, for when B2 works but lending does not | same chain as W3, minus the lending checks |
| **T** | flags: `--no enable-hierarchical-cache`, drop `--hicache-size` | 0 | +0.6..+1.5% (rig A/B: TTFT first -2.6%, wall -3.9% on one rank, with the draft-KV caveat) | ready |
| D16 | `--min-free-slots-delay 16` | 0 | +0.5% (S), below one check's resolution | ready |
| LB | launch bound (`b62/empty_launches.md`) | +1.8 KB | +0.2% (c = 4 us) .. +0.9% (c = 17 us) | **no**: first the 1-minute event check, then build |

**Reading rules (as Batch 56):**
- A check "wins" if it is ≥ +0.7% over its comparison, the gates pass, and TTFT first agrees in sign.
- Cross-day noise is ±1%. Check 3 against check 1 of the same night is the tighter pair.

**Gates on every check:**
- `over_stock_gb` ≤ +1.5 against U. Layout trees add 0.63 GB of scratch before KV sizing: expect +0.6 GB against
  their parent, and KV -115K tokens.
- TTFT later ≤ 2 × stock.
- Agreement and KL as on Nov 16.
- **T:** `cache_hit` ≥ 0.92, no host-pool line, and `max_total_num_tokens` ≥ 2.8M.
- **b-trees:** the server must not get `--enable-eplb` / `--eplb-algorithm` / `--expert-*-mode`, otherwise there is a
  startup AssertionError.

**Trees and flags by the Nov 16 outcome:**
- W2 runs with U's flags (0.78, lending, replicated o_proj); W3 with W2's flags, the layout being its one new thing.
  V5 runs with V4's flags.
- If B2 lost only to memory or KV, U runs at the corrected fraction of `b51/decision_kit.md`.
- Against inert lending or a failing overlap: V4, whose floor, 8 loans and early gather target those two cases; UL
  with lending off if U's B2 measured positive; V5 with lending off, which against R measures the layout plus inert
  lending code. The layout alone helps SP passes: busiest ranks of 22-36K rows go from 3-5 launches to 2; model S -7%
  of the slowest stage.
- If pipelining regresses, the trees need builds on patch-N (N + v2, N + B2, N + layout).

**Why this shape:**
- Checks 1 and 2 each add one idea to the night's winner: a kernel / lending package and a flag.
- Check 3 is the layout on top of check 1's tree, read against check 1 of the same night. That is the cleanest
  measure of the layout, since the noise between same-night runs is the smallest.
- T and the layout are not combined on Nov 17.

## Rig work this plan needs
1. **`launch-size-ab.out`** (running): confirms the layout's gain, about -7% of the stage if the noise correction holds.
2. **Build W3 = W2 + change + b** (`b62/diet/wt-i+change-trimmed+b.diff`, with R2), V5 = wt-j + trim + a / c / c2 /
   c3 / c4, and, if B2 works but lending does not, UL = U + trimmed change. Then run their
   chain: tree compare, route-table check, lending checks, memcheck, server soak, 16K trio.
3. **The 1-minute empty-launch event check** (`b62/empty_launches.md` (a)), to decide whether LB is worth building
   (it is at c ≥ 10 us).
