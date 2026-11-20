---
name: okc-serving-score-elasticities
description: "OKC serving: exact score sensitivities per load point (4 users weighs as much as 32), where time goes per load, decode fixed-cost elasticity, what was ruled out (Nov 17)"
metadata:
  type: project
---

Found 2026-11-17 with `rig/analysis/score_predict.py --base rig/logs/judge-e9e77289.json --scale USERS=1.10` (exact frontier model, PL5 scored run 2.607).

**Score change for +10% at one of our load points (throughput and per-user speed together):** 1 user +1.0%, 4 users +4.5%, 16 users +2.3%, 32 users +4.9% (+20% at 4 users: +9.7%). Elasticities 0.10 / 0.45 / 0.23 / 0.49. Reason: stock's 1-user speed (141 tok/s/user) sits between our 1-user (252) and 4-user (115) points, 74% of the way to the 4-user point, so the 1-user rung mostly reads our 4-user throughput; the 4-user rung reads between our 4- and 16-user points; the 16- and 32-user rungs both read our 32-user throughput (flat beyond our slowest point). If our 4-user speed passed 141 tok/s/user (a 4-user repetition 18.5% shorter) the 1-user rung would read at or above our 4-user throughput.

**Why:** I had weighted 4 users at 0.27 and optimized mostly the 32-user first wave; decode at small batch was under-valued.

**How to apply:** measure at 4 users as readily as at 32; rank ideas with these elasticities. Time shares (calibrated scheduler model, PL5 costs): 4 users = first wave 33%, later-turn prefill 14%, decode 52% (mean batch 3.4); 1 user = 25 / 8 / 60%; 16 users = 50 / 19 / 30%; 32 users = 60 / 12 / 27%. Score elasticities by component: first wave 0.60, decode 0.49 (of which the FIXED cost of a step, 12.7 ms = 62 layers x ~180 us of latency-bound work: 0.34), later-turn prefill 0.17. A decode layer at 1 request on the judge is about: four collectives 56 us, experts on the slowest rank 57, QKV 15, o_proj 7, router ~10, attention 11, slices and glue ~20.

Ruled out with the scheduler model (`research/b86/pdi_sweep.py`, `gate_sweep2.py`): stock `prefill-decode-interval` (loses at 4 users, 1-2% at 16 users only at the TTFT limit), gates above 12 at 32 users. TTFT room exists (later-turn ratio 0.74-0.8 of stock at 4 / 16 users, limit 2) but holding requests shrinks decode batches. Also ruled out: fewer decode collectives, weight prefetch during collectives, multi-candidate verify, mixed prefill + verify batches (reasons in `rig/RESEARCH_LOG.md`, Nov 17 11:45).

Related: [[okc-serving-pipelined-sp]], [[okc-serving-decode-replicas]], [[okc-serving-score-frontier-and-sp]].
