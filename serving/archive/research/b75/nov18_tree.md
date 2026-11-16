# Nov 18 trees by V9 outcome: memory rule, expectations and suspects

**Tree:** patch-X13.diff f069727bb0519fe1 (377,130 B).

`python3 research/b75/read_nov17.py` prints:
- tonight's results against the predictions;
- the memory terms;
- the row (i) / (ii) fractions;
- the model score.

## (i) V9 passes at 4, 16, 32 users and in the scored run (the likely case): X13 at R = 4, the fraction rule

X13 with R = 4, T, o_proj off, lending on.

**Fraction rule** (in `read_nov17.py`, `rule_i`). Inputs:
- P = tonight's pool (`token_capacity`), and O = tonight's over stock (GB), both normalized to 0.73;
- k = 8,425 B / 2^30 per token, a row is 1.581 GiB, and 0.01 of fraction is 1.404 GiB.

Procedure:
1. For R = 4, 3, 2, 1, in that order:
   - f_need = 0.73 + (2.9M·k + R·1.581 − P·k) / 140.4;
   - f = max(f_need, f_keep(R)), rounded up to 0.005, with f_keep = 0.780 / 0.768 / 0.755 / 0.743;
   - the predicted over stock is O + 140.4·(f − 0.73).
2. Take the first R whose predicted over stock is ≤ +1.2 GB.
3. If none qualifies, keep the host tier (drop T) at R = 4 / 0.780.

**What it gives:**
- At the predicted V9 range (pool 2.85-3.4M, over −8.5..−9.5) the rule returns R = 4 / 0.780: pool 2.94-3.6M, over
  −1.5..−2.5 GB.
- The fraction rises above 0.780 only if tonight's pool is below about 2.81M.
- R drops below 4 only if tonight's over stock is above −5.8 GB.

**Expected, against V9's checks:**
- 4 users ×1.03-1.05 (replicas on the decode share, T);
- 16 users ×1.025-1.035;
- 32 users ×1.02-1.03.
- Score about +2.3-3%.

## (ii) A 4- or 16-user check fails with lending, and the lending-off diagnostic passes

Lending is out, so the replicas are out (they require it).

X13 with `layernorm-sp-replicate-o-proj` only (o_proj needs SP, not lending), plus T.
- The fraction is set by o_proj's static cost of about 9.7 GiB (7.75 GiB of full weights + point-to-point buffers) and
  the 2.9M floor. Example: a lending-off pool of 3.6M at 0.73 gives 0.760 → 2.91M, about −5 GB.

**Judge data.** U against S2 was +2.2% at 32 users, with lending on both sides. Without lending the same absolute
saving is a slightly smaller share (E +1.8-2.0%). At 4 / 16 users o_proj acts only on SP passes of 4,096+ rows
(E +0.5-1.5%).

**Expected (E):** with T, and the one-launch layout against the board run:
- 4 users 18,700-19,300;
- 16 users 25,300-26,300;
- 32 users 29,600-30,600.

o_proj has never run on the judge without lending, nor at 4 / 16 users. U's scored run hung with lending on.

## (iii) The check fails with AND without lending

Nothing of ours in the lending path is the cause.

**What V9 has that the board tree patch-M (96756318) did not,** ordered by how cheaply one check separates it. None
can be switched by a flag: lending is excluded by the premise, and T is a new difference, not a suspect.
1. **Eager module loading.** It is an `os.environ.setdefault` under `enable_layernorm_sp` in `engine.py`, and no flag
   turns it off. Way out: `research/b75/patches/patch-V9L.diff` (b29b50c8, 387,196 B) is V9 without the engine.py
   section. Likewise `patch-X13L.diff` (aa238d3c, 376,273 B). The rig has exercised that mode: `RIG_LAZY=1` in the
   cold ladders.
2. **The load-time warm-ups:** routing `load_kernels`, `FusedQKNorm.warm_up`, the pre-capture hook, and the large
   all-gather / reduce-scatter / all-reduce. That is the difference between V9L and V7.
3. **The one-launch route-row layout and the diet:** in V7, not in patch-N (= M + the in-scope dead-code diet,
   equivalent on the board's evidence).

**Bisection, at the failing load with lending off and V9's flags:**
- A = patch-V7 (09fed104) and B = patch-V9L.
- A fails: C = patch-N (0a0aaa16) at the load. A pass points to the layout / diet, a fail to the judge (nothing of
  ours).
- A passes, B fails: the warm-ups; the next tree drops them by hand.
- A and B pass: eager loading. C = patch-X13L at the load, lending off, with T, which validates it where V9 failed.

## (iv) All three checks pass, but the scored run hangs or fails

**What the scored ladder does that no check does:**
- the 1-user rung: 3 reps × 2 conversations, which no check covered;
- rung-to-rung transitions on one server (1 → 4 → 16 → 32) and 35-90 min of uptime;
- the pool filling across rungs, so evictions run from the 16-user rung on;
- the host tier's writes accumulating;
- the replica / lending tables built in the 1-user rung's first pass, not at the measured load.

A check is always a fresh server, so "the same load twice" cannot be had. **The cheapest new coverage is a 1-user
check.**

X13 with lending off (so no replicas), T (the host tier's copies are the next suspect), checks at 1 and 4 users, then
32.

## (v) V9 passes, but gains less than expected: where to look, in order

1. **Memory first** (read_nov17 (b)). If the pool is under 2.75M, the 32-user working set spilled: no component is at
   fault. Use row (i) with the fraction the rule gives.
2. **Lending next.** It is the only component whose gain depends on the judge's routing, and the only per-pass host
   plan plus IPC pulls. Then row (ii) (o_proj, T, no lending).
3. **The one-launch layout last.** It is not flag-switchable and is measured −4..−5% of the expert stage on the rig.
   Only if (ii) also gains too little: an S2-like tree (patch-N + lending v1) by hand.
