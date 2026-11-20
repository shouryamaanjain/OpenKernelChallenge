<role>
R25 (Claude, 01:20 UTC Nov 20). READ-ONLY, CPU only. You have 35 minutes; use them. The user asked again whether both
of us are targeting 3.0. The scored run can still change by FLAGS, or by a byte-neutral edit of constants (29 bytes
free; an edited patch would go into the scored run unchecked on the judge, validated only on the H100). I will run
any 20-minute experiment you name on the H100 while you keep searching.
</role>

<closed_tonight_do_not_repeat>
- Block length 16 (`--speculative-num-draft-tokens`): real weights, lookup on: 24 v 32, 29 v 34, 19 v 31 steps
  (x0.742 pooled), but step(16) / step(8) on a judge rank = 1.31 (1.22-1.40) at every load
  (`research/b130/cost16.txt`): fused verify attention is 8-row only, +2-3 distinct experts per rank and layer.
- Admission gate (12-16 optimal), later-turn pass (no dominant term), first-turn prefix reuse (judge cache_hit 0.92
  where a shared 6.1K prefix would print 0.93), `--speculative-draft-window-size` (compacts the draft cache only),
  adaptive speculation (EAGLE only), lookup gate constants (plateau).
</closed_tonight_do_not_repeat>

<mandate>
Find the largest remaining lever that is a FLAG or a BYTE-NEUTRAL constant, with numbers. Places I have not
re-examined tonight, each tuned days ago under other constraints:
1. Thresholds inside our patch (tree `research/b125/q31/tree-cand31/python/sglang`): pooler / unpooler slice limits
   (512 / 64 rows, `kernels/ops/communication/muse_spark_all_gather.py`), expert replica rule (forwards <= 1,024
   tokens), lending threshold (5,120 tokens), SP minimum (4,096; SP passes are eager: 34 launches + 5 collectives per
   layer for 0.77 ms of GPU work on a 753-row pass), prefill graph buckets (to 2,048), experts kernel variant
   switches (rows8 / rows32 / full), `SGLANG_SPEC_TP_SYNC`, anything keyed on 8 requests or 64 rows that a 16- or
   32-request decode step falls off.
2. The decode step at 16-32 requests: 37 ms at 32 on the judge = 12.7 fixed + 0.77 per request. What is the 0.77
   made of (`research/b127/gpu-frontier/findings.txt`, `research/b130/gpu-frontier/blk8-anatomy.txt`), and is any
   part of it a threshold effect (a fast path that stops at 8 requests) rather than physics?
3. The first-turn wave (61% of the 32-user rung, elasticity 0.60): flags `chunked-prefill-size`,
   `max-prefill-tokens`, `layernorm-sp-pipeline-part-tokens`, `swa-full-tokens-ratio`, `mem-fraction-static` (we
   sit 7.7-8.9 GB BELOW stock in memory: is anything bought by spending 9 GB per GPU?), with the calibrated
   simulator `research/b86/sched_sim_pl.py` / `research/b125/gate_d2.py`.
4. Per-user speed slack: at 32 users our per-user speed (25.1) may fall to 17.4 before the 16-user rung stops reading
   our 32-user throughput. Is there any flag that trades that slack for throughput other than the gate?
For each candidate: expected score change with arithmetic from our files, the exact flag or file:line and new
value, and the H100 test that would kill it in 20 minutes. Rank them. If nothing reaches +1%, say so plainly and
give your best three below that.
</mandate>

<output_contract>
At most ~400 words. Ranked list first.
</output_contract>
