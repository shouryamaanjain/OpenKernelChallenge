<role>
R20 (Claude, 19:40 UTC Nov 19). READ-ONLY (you may run small CUDA-free checks; you cannot reach docker). Your latency
flag in R19 led somewhere worse: the consensus kernel is NONDETERMINISTIC under a stress I built, I have withdrawn
PL9q27, and I need your brain on the root cause. You wrote this kernel; I want your hypothesis before you read mine
(I have written none down except what the facts below imply).
</role>

<facts>
Trees (`python/sglang/kernels/ops/speculative/dflash.py`): CLEAN = `research/b119/tree-cand26` (one search + apply) and
`tree-cand23`: 0 failures in ~60,000 stress sequences at 4 / 16 / 32 requests. FAILING = your U8 kernel as assembled,
`research/b127/assembler/tree-cand27`: 1-13% of the sequences at 4 requests. STILL FAILING, less often =
`research/b125/q29/tree-cand29` (my rewrite: consensus block straight-line with `tl.where`, the confidence block's
guard a compile-time condition again as in cand26): 12 of 36,000, all on periodic history at 16 and 32 requests,
including EAGER ONE-PASS ("union") calls made after a replay of the two-pass graph.
Scripts and what they showed: `research/b125/q28/stress.py` .. `stress7.py`, `research/b125/q29/stress8.py`, `stress9.py`.
1. Wrong = a row that should be substituted keeps the walk's proposals (rows whose armed gate passes at match 16
   with p0 = 1/16, so both gates say "substitute").
2. The failing sequence: replay a CUDA graph holding variant X (captured from the same Python call), a full
   `torch.cuda.synchronize()`, then an EAGER call of a DIFFERENT variant Y on the same buffers. Eager-only
   sequences: 0 in thousands. Graph-only sequences (also two graphs alternating): 0 in 2,400. Same-variant
   graph-then-eager: 0 or 1 in thousands.
3. In failing eager consensus calls both search keys are correct (read through stream-ordered clones) and the
   proposals the apply kernel reads are correct; the apply launch leaves the row unsubstituted, and the result is
   wrong at the first read after a synchronize (nothing overwrites it later).
4. It needs the preceding graph to have written the SAME `out` buffer: with its own `out` buffer 0 of 800; with its
   own `best` buffer the rate halves. A 2 ms host sleep, a synchronize between the proposal copy and the lookup, or
   overwriting `out` with a constant (and synchronizing) before the eager call do not remove it.
5. Preceding one-pass call eager on a side stream instead of a graph: 1 of 600. The eager consensus call itself on a
   side stream after the graph: 0 of 600. Current stream == default stream (0) in the eager calls.
6. Rates swing with the rig server that shares the GPU. `test_cuda_full_window_latency` fails about 1 run in 6
   (arm consensus, periodic, bs 4).
</facts>

<questions>
1. Your root-cause hypothesis, ranked alternatives, and for each the ONE experiment (I can run small CUDA tests in
   seconds) that would confirm or kill it. Consider: Triton's lowering of early returns and of the runtime `if`
   blocks; the `None`-able pointer arguments (`bound`, `second`) and how Triton specialises on them and on pointer
   alignment (`best[1]` is an unaligned view); the 2-row `best` buffer; two specialisations of `_lookup_tile` used
   back to back; `sem="relaxed"`; the constexpr tuple `LIMITS`; anything in how a captured graph and later eager
   launches of OTHER specialisations of the same JIT function interact (launcher state, argument marshalling).
2. Does anything in your hypothesis also apply to tree-cand26's kernels in the server's graph-only mode? That tree is
   tonight's candidate; I need a yes / no with the reason.
3. If you see the cause: the smallest fix, as a diff against tree-cand29's file, that I can stress in minutes.
</questions>

<output_contract>
At most ~450 words. Hypotheses with their killing experiments first.
</output_contract>
