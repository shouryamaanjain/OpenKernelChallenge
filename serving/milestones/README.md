# Milestones

Every scored run that set a new best for this team among the runs inside every rule, in time order (7 runs). Each is included here as
`NN_<patch>.diff`: the exact patch file that was submitted (sha256 in `../results/submissions.csv`). Its launch flags are in the same csv
(`flags` column) and in the run's JSON under `../results/judge/scored/`.

| # | UTC | job | score | source | included as |
|---|---|---|---|---|---|
| 1 | 2026-11-12 19:57:29 | `546c0c4b2e624a64` | 1.2605 | patch-moe2.diff | `01_patch-moe2.diff` |
| 2 | 2026-11-13 02:45:22 | `3a88d2c67a4147c6` | 1.5883 | patch-B.diff | `02_patch-B.diff` |
| 3 | 2026-11-14 08:25:52 | `fe6bf0cda4ec4677` | 1.8649 | patch-E.diff | `03_patch-E.diff` |
| 4 | 2026-11-15 04:29:34 | `724b81b5cf7242ab` | 2.2823 | patch-M.diff | `04_patch-M.diff` |
| 5 | 2026-11-18 03:00:33 | `04114142b8154112` | 2.5524 | patch-PL9q1.diff | `05_patch-PL9q1.diff` |
| 6 | 2026-11-19 02:48:28 | `8fe555e7d6f0400f` | 2.7543 | patch-PL9q12.diff | `06_patch-PL9q12.diff` |
| 7 | 2026-11-20 03:16:29 | `39c62dbb47e042c8` | 2.8166 | patch-PL9q31.diff | `07_patch-PL9q31.diff` |

## Scored runs that were not bests

| UTC | job | score | source | why it is not a milestone |
|---|---|---|---|---|
| 2026-11-16 03:29:36 | `da9466028bf6407c` | - | patch-U.diff | crashed: the server hung in the full run and the judge's watchdog stopped it; no rung was reported |
| 2026-11-17 03:13:22 | `e9e77289555248f0` | 2.6070 | patch-PL5.diff | judge passed it, but memory read +13.5 GB over stock against the +2 GB rule: flagged, not counted as a best |
| 2026-11-19 03:38:55 | `9c8a69be8ba84d98` | - | patch-PL9q12.diff | duplicate: an exact resend of the previous scored run, not rerun by the judge |

The patches of these runs are in `../archive/` (`patch-U.diff`, `patch-PL5.diff`; the duplicate resent `patch-PL9q12.diff`, milestone 6).
