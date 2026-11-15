# Batch 55 job 3: `--min-free-slots-delay` with lending v2, replicated o_proj and pipelined collectives (CPU model)

**Model.**
- Batch 36's calibrated scheduler model: 34 members of `calibration_joint_v2.json`, patch-M costs, each with its wall
  offset; 4 seeds.
- The cost of an SP batch of R rows is rescaled by the mechanisms each stack adds, as functions of R
  (`delay_sim.py`, E):
  - **Lending:** expert part (57% of an SP batch's per-row cost) x0.80 at ≥ 6,144 rows, x0.87 at 5,120-6,143 (V2's
    H100 bench). S2 lends from 8,192.
  - **Pipelining (R onward):** collectives (20%) hidden by 12.5% at 8,192-16,383 padded rows (2 parts) and 20% at
    ≥ 16,384 (4 parts).
  - **Replicated o_proj (U):** x0.965 on every SP pass.
  - **R's F1 at decode:** x0.97 on the decode step's constant.
- Variant "half": lending at half the bench gain.
- The reference reproduces the judge: M at N = 12 = 28,467 (check 28,448 / scored 28,655).

## Predicted 32-user tok/s/GPU (ensemble median [member range]; `delay_sim.log`)
| Stack | N = 8 | **N = 12** | N = 16 | N = 20 |
|---|---|---|---|---|
| M (today's scored) | 27,858 | **28,467** | 28,598 | 28,400 |
| R | 28,390 | **29,091** | 29,204 | 29,048 |
| S2 (lending ≥ 8,192) | 29,956 | **30,635** | 30,934 | 30,741 |
| U | 30,422 | **31,097** | 31,414 | 31,233 |
| W = U + V2 (lending ≥ 5,120) | 30,439 [29,361-31,145] | **31,215** [30,407-31,766] | 31,445 [30,802-31,846] | 31,237 [30,520-31,693] |
| W, lending at half the bench | 29,648 | **30,386** | 30,574 | 30,365 |

**Paired per member, against N = 12 on the same stack** (`delay_paired.log`):

| Stack | N = 8 | N = 16 | N = 20 |
|---|---|---|---|
| M | -1.98% (0 / 34 better) | +0.23% (p10..p90 -0.13..+0.96; 26 / 34) | -0.35% (11 / 34) |
| W | -2.59% (0 / 34) | **+0.53%** (p10..p90 +0.05..+1.30; **31 / 34**) | -0.08% (14 / 34) |
| W, half | -2.34% | +0.46% (31 / 34) | -0.15% |

**Batch shapes in W's median member:**
- N = 12: 41.5 later-turn SP batches of 6,618 rows (8.6 requests). They now lend, but they are below 8,192 rows, so
  they are not pipelined.
- N = 16: 31 batches of 8,828 rows (11.7 requests). They lend and pipeline.
- But the gate drains the decode batch: mean 23.1 -> 19.9, so 987 -> 1,148 steps.

**TTFT p90 at 32 users (W).**
- Later turns: 1.44 s (N 12), 1.85 s (16), 2.41 s (20), against a gate of about 6.9 s (2 x stock's 3.47 s).
- All turns: 1.67 / 2.11 / 2.59 s. First turn: 73.2 s at every N.

## Answer
**12 is still within about 0.5% of the best value. The new mechanisms tilt the trade-off only slightly toward 16.**
- N = 16: about **+0.5% at 32 users** (31 of 34 members positive; it was +0.2% on patch-M costs). About +0.25% score.
- Unchanged:
  - 16 is inert at ≤ 16 users (`allocatable = 32 - running ≥ 16`; Batch 36, V);
  - 20 triggers at 16 users, where Batch 36 put the later-turn TTFT p90 (0.73-0.79 s) at or above the 0.67-0.72 s gate;
    and it gains nothing at 32 here;
  - 8 loses 2-2.6%: its batches fall under the 4,096-row SP threshold.
- **One check cannot resolve +0.5%** (a single 32-user rep is about ±1%).
- If a later scored run is going out on a stack that has been checked at 12, moving it to 16 has a small positive
  expectation and no gate risk at 32 users. Keep the Nov 16 checks at 12 for clean comparisons.

**What to check on the rig first** (one-rank 20-layer `-rank32` rig, `tests/run_interval_ab.sh`, about 1 h, on the
V2 / U tree):
1. **Requests and rows per later-turn batch at N = 12 vs 16, 32 conversations.**
   - The Nov 14 rig measured 6.67 requests at N = 12, where the model says 8.6.
   - If N = 16 lands below about 8,200 rows (about 10.9 requests), its pipelining gain disappears. The +0.5% then
     shrinks to about +0.3%.
2. **That those batches actually lend** (shim `RIG_LOG_LENDING=1` on a multi-rank run; loans per stage at about 7-9K
   rows).
3. **The decode-batch drain:** steps and mean decode batch per run. The model's 987 -> 1,148 steps is the cost side.
   If the rig shows a larger drain, 16 loses its edge.
4. **Nothing else changes:** memory (batches ≤ a chunk) and the 16-user rung (inert by code).
