# Batch 69 job 3: what each shelf item is worth (after Nov 17's V7 runs)

**Inputs:**
- The shelf:
  - X7 = V7 + replicas (6efbf210ca8c7987, 400,987 B; flag `layernorm-sp-expert-replicas=N`; 1.7 GB per row per rank;
    +0.012 of mem-fraction per row to keep the KV pool);
  - W5 (the replicated o_proj at 0.78, which carries the all-to-all);
  - T (`--no enable-hierarchical-cache` with `hicache-size` dropped);
  - the trim (`b69/trim/`).
- The score weights (Nov 14 exact model, `rig/analysis/score_predict.py`). A +10% gain at one load is worth:

  | Load | Score gain |
  |---|---|
  | 32 users | +5.0% |
  | 4 users | +3.7% |
  | 1 user | +1.8% |
  | 16 users | +1.6% |

  So 32 users ≈ 0.50, 4 users ≈ 0.37, 1 user ≈ 0.18, 16 users ≈ 0.16 (elasticities).
- The replica op numbers (`rig/logs/decode-replica-op-b.out`).

## 1. What each shelf item is worth (E, ±40%)

**Replicas.** The throughput gain at load c is about f_dec(c) × s_exp(c) × (1 - op ratio). The two shares (E, from M's
scored rungs):
- **f_dec(c):** the GPU time in decode steps, from e2e / decode-p50 per user: about 0.65 / 0.5 / 0.35 / 0.25 at
  1 / 4 / 16 / 32 users.
- **s_exp(c):** the expert op's share of a decode step: 60 layers × the slowest rank's op (80 / 141 / 202 / 249 µs)
  against the step time, about 0.44 / 0.45 / 0.45 / 0.5.

| Item | 1 user | 4 users | 16 users | 32 users | Score (elasticities) | Hang exposure (`b68/hang.md`) |
|---|---|---|---|---|---|---|
| Replicas R = 2 (op ×0.913 / 0.901 / 0.944 / 0.953) | +2.5% | +2.2% | +0.9% | +0.6% | **+1.6%** | decode only; mem-fraction 0.754 |
| Replicas R = 4 (×0.846 / 0.865 / 0.910 / 0.940) | +4.4% | +3.0% | +1.4% | +0.7% | **+2.5%** | mem-fraction 0.778 ≈ U's 0.78 (suspect 2) |
| gsim table v2 (job 1, measured): -0.10 / -0.29 / -0.37 / -0.35 busiest experts at R = 2 and -0.07 / -0.17 / -0.21 / -0.17 at R = 4, against X7's table (which already uses 16K rows) | | | | | **+0.2..0.3%** on either | code change: a new tree; +5.4 KB |
| W5 (o_proj; U vs S2 on Nov 16: +2.2% at 32, confounded with 0.78 and the RMSNorm) | ? | ? | ? | +1..2.2% | **+0.8..1.5%** | carries the all-to-all (part of suspect 1) and 0.78 (suspect 2); R = 4 does not fit beside it, R = 2 only at 0.81 |
| T (E56-1) | | | | | **+0.3..0.8%** | removes the HiCache machinery; at 32 users the pool is 3.60M against 2.75M demand |
| Trim | 0 | 0 | 0 | 0 | 0 | removes dead suspect-1 code; -10.3 KB |

**Ranking** (expected score gain × chance it passes its checks and scored run):
1. **X7 at R = 4 (+ trim, + T, + gsim table if validated): about +2.5..3.6%.**
2. X7 at R = 2: about +1.6..2.4%. Use it when the 0.78 regime is suspect.
3. W5: about +0.8..1.5%, with the most hang exposure.
4. T alone: +0.3..0.8%.

W5 and X7 at R = 4 do not stack within the memory gate. So once X7 is in, W5's only use is as a fallback when 32-user
throughput is the problem.

## 2. Readings and reasons by V7 outcome

- V7 runs at 4 and 16 users, then at 32 users. A diagnostic at a failed load runs without
  `layernorm-sp-lend-experts`.
- **All pass:** X7 (R = 4, mem 0.778, + trim, + T) is the biggest shelf item: decode-only code, away from the hang
  suspects. If V7's memory numbers come in close to the gate, R = 2 at 0.754 costs about -0.9% (E).
- **A load fails with lending, the lending-off diagnostic passes:** lending is implicated at the load-specific band.
  V7 without lending ≈ N + layout (N's check: 28,448 tok/s at 32 users), E 29.0-29.4K with the layout gain. The
  replicas add the decode gain.
- **The diagnostic fails too:** the hang is in V7's layout / combine or outside our code. Tests: V7 at the load again
  (repeatability), patch-M (the board run, 2.2823) or N at the load with the Nov 15 flags (control: judge or node),
  V7 + T at the load (removes HiCache). The R3 fuzzer result says the kernel sequence is clean, so weight the control.
- **32 users fails, 4 and 16 pass:** new territory, since 32 users passed with lending v1 (S2, U). Test lending v2 at
  32 by dropping it.
- **32 users passes but low:** replicas and T add little at 32 users (+0.7%, +0.3..0.8%). If 32 users is short by more
  than 1.5%, W5 is the only shelf item that moves it.
- **Checks pass, the scored run hangs:** 1 user is the one scored load no check covers. Lending is the factor U and V7
  share against M / N, which completed their ladders; with two scored hangs on lending trees, lending goes.
- **Board:** `okc withdraw` exists, which suggests runs stay on the board; the docs do not say whether a later, lower
  score replaces a higher one.

## 3. Settings

- **X7 at R = 4:**
  - `--flag layernorm-sp-expert-replicas=4 --flag mem-fraction-static=0.778`;
  - memory against the gate: V7 has about 10 GB of headroom to stock + 2 GB, so it fits (coordinator).
- **X7 at R = 2:** 0.754.
- **T:** `--flag 'no enable-hierarchical-cache'` with `hicache-size` removed. One argv word (verified in b67 / b68).
