# final/

## `submission.py`: the board entry (v182)
- Job `93600cf4eb704403` (scored), speedup **1.6052** (CI 1.581-1.629), 9/9 tests.
- Original file: `scratch/runs34/sub_v182.py`.
- Contents:
  - The final kernel set: rd / mq / wq / wqx / wqxp / dg / og / ol / lt and the router kernels rq / rrt / rtc2 /
    rtz / rtzy / rts.
  - The in-prepare tuner with judge-evidence incumbents (`INCUMBENT`, kept unless beaten by `TUNE_MARGIN` = 0.3 µs in
    `prepare()`).
  - The candidate tables `CANDS`.
- Per-shape times: `../results/profiles/sub_v182.93600cf4eb704403.txt`.
- Per-load speedups: decode 1 1.808, decode 16 1.686, decode 32 1.550, verify 1 2.200, verify 16 1.341,
  verify 32 1.228.

## `v183_clean.py`: the clean final configuration (v183)
- Job `f34f4c58cdd1417b` (scored), speedup 1.5911.
- v183 = v182 minus the forced "EARLY" mq twin candidates for o m=32 and pooler m=32. That route family was closed:
  the fixed tuner rejected it by margin. The incumbent table and the module name changed with it.
- The kernels are otherwise identical. The judge-evidence level of v182-v185 is 1.5872-1.5875, against a run-to-run
  spread of about ±1%. So the 1.6052 vs 1.5911 gap is draw noise, not a code difference.

## How the board entry differs from the best-ever score
The best score the problem ever recorded was exp38s, 1.6056 (job `b8085aa53baf4cc7`, `../milestones/25_exp38s.py`).
That was a high draw of an older build: its judge-evidence level was 1.5802. It was withdrawn so that the final
reruns would use v182's code. At export time the board display still listed the withdrawn 1.6056 row.

## Final outcome
The challenge closed on Nov 5 07:59 UTC, and the organisers' kernel review finished on Nov 11. The board entry stayed
v182 (1.6052); exp38s (1.6056) stayed withdrawn. The team's final overall standing across the four kernel problems is
#76 of the top 100. On Nov 20 the muse_bf16_proj board display still listed the withdrawn exp38s row (1.6056, rank 49
of 1,740), although the judge API reports that run withdrawn.
