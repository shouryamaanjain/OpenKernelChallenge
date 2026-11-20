# Measurements from the H200 window plans (Nov 1-5)

These are measurements and technical facts from the plan files written for each H200 window (`dev/nov1_plan2.txt` …
`dev/nov5_plan.txt`). Those files are otherwise operational and are not included. Only items missing from
`RESEARCH.md` are kept.

"H200" means an in-layer paired A/B on the judge: two copies of the variant against identical-code controls.
"Local" means the H100 judge replica. Percentages are speedups per load (+ is faster) unless marked otherwise.

## Nov 1

- Candidate final7 = `finalize(sub_v356r.py)`, 983 KB. It is v338 plus bnd7, our register-row boundaries for T > 32.
  v338 is the final5 code with dead code stripped and the attention workstream's LV8 lean8s.

## Nov 2

- Rebuilt ab172, local (H100, on `sub_v396p.py`):
  - B (final16 = XB + FR + QWQ + OG8) over A: 1.0040 (d1 1.0093, v1 1.0064).
  - C (HS off): d32 0.9918, d16 0.9945.
  - D (G3_32): neutral at v32.
  - From E: QWQ is worth +0.17% at d32, OG8 +0.6% at v1.
- MoE workstream (H200): WGSA1 = 118 (phase-A cost scale) helps only at bs 256, and only under grid-92 emulation. No
  start-up or phase-B-spread change was H200-validated.
- D1K, the MoE workstream's T = 1 kernel: its d1 score on that board rose from 3.252 (v221) to 3.316 (v237), with
  `-DD1_PMAX=32 -DD1_LEAN -DD1_DQA -DD1_CHOIST -DD1_CRED`. Using it in the layer needs:
  - moeprep, since in-moe8 routing (FR) is off at d1;
  - the plain T <= 8 unpooler and bnd4, without z-mode.
  The earlier in-layer test of D1K (ab147) was neutral.
- T = 256 glue (local):
  - lfin adds +5.6 us at T 256. It processes two tokens per CTA serially; overlapping their L2 round trips was
    estimated at about -1.5 us at verify 32 (not built).
  - bnd7 #1 / #2 take 6.9 / 9.2 us at T 256.

## Nov 3 (H200 results for the 16:00 probes)

- **ab218, XMOE stream-K cost tables** (base = the compiled default tables):
  - d32: the T88 variants +0.09 / +0.28 / +0.32; T96 +0.79; T2 (all phase-A costs -30) +0.86. Identical-code controls
    +0.23 / +0.05.
  - v16 / v32: every variant was worse than the defaults (T4 -3.1 / -2.3%, T2 -0.5 / -1.8%).
  - Bucket 0 (T <= 48) took T2's table `((82,105,110,128,143,155,170,177), (70,74,85,93,102,114,126,144))`. Buckets
    2 / 3 kept the defaults.
- **ab236, ZF** (z-mode unpooler at T = 1 + E16P):
  - K (Z4 + E16P): d16 +0.97, d1 +0.29, v1 +0.18.
  - Z4 alone: d1 +0.22.
  - E16 alone: d16 +1.08.
- **ab247, CDR** (the 256 consumer threads drain the CTA's last split-K segment in wgemm / wgemmc, instead of a single
  drain warp):
  - C: d32 +0.32, d16 +0.53, v1 +0.73, d1 +0.06.
  - Replicate C2: +0.34 / +0.52 / +0.61 / +0.19.
  - Controls within +-0.33.
- **ab252, UNPACE 2** (the pooler issues its remaining tiles at its PDL wait):
  - d1 +0.18 / +0.51 (two copies).
  - v1 -0.23 / -0.11 (control v1 -0.39).
  - d16 +0.13 / +0.16.
- **ab256, LTS** (the d1 sliding attention triggers the o-proj launch before its PDL wait): d1 +0.05 / +0.55, against a
  control of +0.05.
- final44n (final44 with the verify-full cluster capacity 62 -> 60):
  - Cold `prepare()` 201 s locally (about 140 s on the H200).
  - 13/13 tests.
  - Held-out seeds 31-35: 40/40.

## Nov 4

- Projection workstream, standalone H200: these results dropped the in-layer probe for these knobs.
  - `PREW32 6`: +0.57 us (worse).
  - The <16,12> pooler ring at T 9-16 (`PSS16 6`): +0.71 us (worse).
  - `PCAP1`: flat.
