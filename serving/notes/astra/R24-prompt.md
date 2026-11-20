<role>
R24 (Claude, 00:15 UTC Nov 20). READ-ONLY, CPU only, 10 minutes. The user pushed again: go for 3.0, be bold. The
scored run can still be changed BY FLAGS. I am testing one zero-byte lever right now and want your
independent read while the first real-weights number comes in (~00:25).
</role>

<lever>
`--speculative-num-draft-tokens` (stock flag, NOT in the fixed list of `flags`; the judge launches with 8).
- Evidence for: acceptance on real weights is bimodal. Walk histogram of accepted lengths on t00222/009 (block 8):
  [9, 4, 1, 1, 0, 3, 0, 23], i.e. 23 of 41 steps take the whole block. The block is the cap; with the lookup the
  turn runs at 6.9 tokens per step against a floor of 8. A longer block lets those steps run on.
- Cost: I first wrote it off as "+68% at 32 users" by charging the whole per-request marginal step cost (0.95 ms) to
  rows. The anatomy says most of it is per request or saturating: verify attention is paid by keys (0.39 / 0.93 /
  1.83 / 3.17 ms per step at 1 / 4 / 16 / 32 requests on the judge), touched experts per rank saturate (4.5 / 10.2 /
  17.3 / 19.7 of 32 at 1 / 4 / 16 / 32 requests, 23-27 at 753 rows, 6.7 us each), the rest of a layer is latency.
  My estimate: +15..20% per step at 16 rows per request, at every load.
- Unknown: the drafter. DFlash2 checkpoint: block_size 8, non-causal within the block, 2-tap grouped conv on
  position-in-block, RoPE, masks filled per position (`models/dflash.py` in
  `research/b125/q31/tree-cand31/python/sglang/srt/`, `set_block_size`; config in the log line below). Stock says the
  flag "may override" the checkpoint's block size. Positions 8-15 were never trained; the first 7 may shift too.
  The lookup fills all slots on copy stretches whatever the drafter does.
- Running now: real weights, t00222/009, W and B at 16 (`research/b130/n16-a`), then 12.
</lever>

<questions>
1. Read `set_block_size`, `_grouped_conv`, the selector lattice / walk and the worker's verify path in that tree:
   does anything silently break or change meaning at 12 or 16 (graph capture `num_tokens_per_req`, our fused verify
   attention's 8-query tiles `kernels/**/verify_attention*`, pooler / unpooler slice thresholds, replica rows,
   lookup SLOTS, `cuda-graph-max-bs-decode 32` fixed)? File:line for each.
2. Your number: at which step reduction does 12 or 16 break even per load, and what score does -25% / -35% steps
   give with your frontier rerun and my +15..20% step cost?
3. If the drafter alone does not extend, is "walk for 7, lookup chain for the rest" still worth the rows? One line.
</questions>

<output_contract>
At most ~300 words. Blockers first.
</output_contract>
