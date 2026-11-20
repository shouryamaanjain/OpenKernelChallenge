# muse_bf16_proj - Nov 4 summary (written 10:25 UTC)

## Standing
- True level of our code, all 194 judged H200 runs combined: ~1.587 (today's 7 completed scored runs: mean 1.586,
  sd 0.008, best 1.5961). exp38s was a ~2.5 sd draw; final reruns of any of our builds should land ~1.585-1.59.
- The decode-layer session adopted our faster qkv code words (T=1 613+VE+LEAN, T 2-8 741+VE+LEAN).

## Final build candidates (all validated: 9/9; v184 also 200/200 nearby shapes; v181 lineage seed-99 candcheck 0)
- `scratch/runs34/sub_v183.py` (scored f34f4c58, pending): judge-best incumbents everywhere + tuner fix + og CH2 / X3 OCC
  challengers (TUNE_MARGIN 0.3). The clean final config.
- `scratch/runs34/sub_v184.py` (scored 102966a7, pending): v183 + 3 small incumbent changes (o m=32 X3 MINB2 66816,
  qkv m=1 LEAN 301741175075766885, pooler m=128 lt 3).
- Pending also: v181 (f9c2cecb, router TLE forced; expected slightly worse), v182 (93600cf4, mq EARLY forced; tuner
  rejects the pooler twin), CHECK probe_lt (2f75acb8, H200 cuBLASLt sweep of the 4 cuBLAS shapes).

## Real changes today
- Tuner fix (`scratch/runs34/mk_tunefix.py`): the judge-best incumbent always reaches the final tuner rounds (before, a
  noisy round 1 could drop it: v172 unpooler m=1 lost ~0.2 us).
- Selection: judge-best incumbents (194-run evidence), judge top-3 pruning (`judge_topk.py`).
## Closed today (H200 evidence; the H100 misled on every startup / streaming twin)
- Router TMA / paced / TLE twins (m=256 tie, m=128 +0.3..0.6 us), mq EARLY (pooler m=32 +2.1 us!, o m=32 tie), rts EARLY
  (H100 slower), og CH2 (tie), X3 OCC (tie / -0.1), TMA-fed rd (excludes NE), qkv balance, F11, m=128 / 256 retiling.

## If continuing
- Only spend on genuine changes.

## Update 14:00 UTC
- this problem's rank does not enter the gate.
- okc status shows withdrawn = True; the public board was still showing the old row at 14:00 (cache?).
- v182 checks: 9/9, broad nearcheck 200/200, nearby-speed survey: no real slowdown (off-bucket fallbacks are the same
  cuBLAS calls SGLang makes).
- Today's scored runs: v172 1.5862, v175 1.5723, v176 1.5919, v173 1.5961, exp54 1.5798, v177 1.5890, v180 1.5843, v181
  1.5915, v182 1.6052, v183 1.5911, v184 1.5833, v185 1.5674 (slow node).
- Closed today: mq ROT, TLB first touch, mq96 cluster-5 qkv m=32, carveout cost, LDG-fed RS wgmma (old note), lt sweep
  (pins at the best), rd PDL + L2 prefetch for the layer pooler (patch scratch/dlpdl/dl_rd_pdl_patch.py works standalone,
  loses in-layer).
