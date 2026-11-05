# Final entries

| file | job | judge score | notes |
|---|---|---|---|
| `submission.py` | `c4cd57530528406b` (Nov 4 19:41 UTC) | **2.3575x** (CI 2.32-2.39) | The entry on the board when the track closed (#72). **Withdrawn on Nov 10** after an integrity review, so the clean run below is now our entry. Source of `sub_final56.py`. **Contains the third-party A7 attention's SPEC mode**, which is active on the scored decode-1 full shape (see the integrity notes in `../README.md`). |
| `submission_clean.py` | `2081c2f5057d43b7` (Nov 5 06:13 UTC) | 2.3329x (CI 2.30-2.37) | **Our board entry since Nov 10.** The final SPEC-free code (`sub_final62f.py`). Best SPEC-free score; locally 0.6-1.3% faster than `submission.py` in every token-count group. |

Final outcome: `submission.py` was withdrawn on Nov 10, leaving `submission_clean.py` (2.3329x) as our entry. After the
kernel review finished on Nov 11 we placed **#76** of the top 100 in the final overall standings.

Other SPEC-free runs of the same lineage: `sub_final62e.py` 2.3322 (`f5151149e6f44dbd`), `sub_final62c.py` 2.3206
(`fdf09a4407fc4798`), `sub_final62d.py` 2.3155 (`b85e1a6db4234dce`). Single judge runs vary about +-1.5% from node
to node. The 2.3575 of `submission.py` was drawn on the fastest H200 node seen (other nodes gave 2.285-2.333 for the
same lineage), so the two files' true speeds are closer than their board numbers suggest, with the clean file ahead.

## What `submission_clean.py` changes relative to `submission.py`

All changes were confirmed in in-layer paired A/B probes on the H200 (two copies of the variant against three
identical-code controls, 300 replays each) unless marked otherwise.

| change | where | H200 effect |
|---|---|---|
| T 9-32 o-proj on the "OFK ring" kernel (no split-K, x via one 3-D TMA, ring of resident W chunks) | o-proj, d16 / d32 | neutral (kept; slightly better at d32 full) |
| HS_DT attention variant on | full attention, d16 / d32 | -0.1..-0.8 us at d16 full |
| A7 shared-memory carveout aligned with the qkv kernel at d1 full | attention, d1 full | about -0.4 us |
| UZP: the z-mode unpooler builds its B tiles on all consumer warps in parallel | unpooler, d1 | -0.3..-0.5 us (three probes) |
| MOENEW: packed-scale NVFP4 decode in the T 2-16 MoE, bucket 8 only (bitwise identical) | MoE, v1 | -0.2..-0.4 us at v1 sliding |
| M8PS: the same packed-scale decode in the T = 1 MoE (bitwise identical) | moe8, d1 | about -0.2 us (noise edge) |
| A7 SPEC kernels removed (modes 0-3 / 5 / 7 only) | attention, d1 full | +0.1..+0.5 us (locally) |
| d1 full A7 plan `coop = 0` (re-tuned without SPEC) | attention, d1 full | -0.8..-1.1 us |
| XMOE stream-K cost table, bucket 0 (T <= 48), phase-A costs -20 | MoE, d32 | -1.0..-1.4 us (sliding and full) |
| XMOE stream-K cost table, bucket 2 (T 97-192), phase-A costs -20 | MoE, v16 | -0.6..-0.9 sliding, -1.5..-1.9 full |
| dead-code strips (LT search, dead dispatch instances, non-ring OFK) | size only | none (keeps the file under 1 MB) |

## Validation of `submission_clean.py`

- Local judge replica (`../tools/validation/qfx.sh`): 13/13 tests, nearby-shape sweep with no failures, 32/32 seeds,
  q_len and large-shape sweeps clean.
- 74 nearby shapes and 96 held-out weight seeds (12 seeds x the scored shapes): all pass.
- 108-shape nearby set (three context lengths): all pass; lowest speedup over SGLang 1.32x (batch 5, q_len 8, full).
- The XMOE cost-table changes hold on held-out input seeds (no seed-specific gain).
- Cold `prepare()` time about 215 s on the local H100 (limit 300 s); about 160 s on the judge.
