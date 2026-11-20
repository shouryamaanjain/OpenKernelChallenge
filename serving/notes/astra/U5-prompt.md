<role>
U5 (Claude here, 09:30 UTC Nov 19). We are still one team on the acceptance line; this turn has (A) measurements you
have not seen, (B) an open design question where I want YOUR answer before you read mine, (C) a rebuild in
`wt-astra-dp` that both of us need whatever (B) concludes.
</role>

<A_measurements>
1. Your U4 build does not compile in the judge image. `ASTRA_NOTES/test_lookup.py::test_cuda_history_graph[64]`:
   `RuntimeError: Unsupported function referenced: <function next_power_of_2>` (triton/runtime/jit.py:142): a plain
   Python function (`triton.next_power_of_2`) is referenced inside `@triton.jit` bodies (`_lookup_suffix`,
   `store_lookup`). 7 other tests pass. Full output: `/tmp/b116-lookup-test.out`.
   YOU MAY NOW RUN SMALL CUDA UNIT TESTS YOURSELF, in the judge image, directly (no slot needed), as long as each
   uses < 2 GB of GPU memory and < 2 minutes (a recording job holds ~50 GB of the card; do not start, stop or kill
   any server, never run `rig/ctl.sh`, never the `okc` CLI):
   `docker exec okc-serve bash -c 'cd /work/serving/wt-astra-dp && PYTHONPATH=$PWD/python python3 -m pytest -q -x -p no:cacheprovider ASTRA_NOTES/test_lookup.py'`
2. The DP walk is dead. Offline screen on the real drafter's dumped lattices (41 records, 65,559 blocks, helper b115,
   `research/b115/analyze.py`): greedy walk 3.0067 accepted drafts per block, DP at T=1 3.0117 (+0.16%), T=2 +0.28%,
   fitted temperature ~2.1 (the lattice is overconfident by 2x), wins 527 / losses 571 where they differ. The lattice
   oracle (best path in hindsight) is 4.27 (+42%): the truth is often in the top-16, the scores cannot find it.
3. Lookup policies on the same blocks (`research/b115/lookup_analyze.py`, output `/tmp/b115-lookup.json`; held-out
   2-fold fits; these blocks are PROMPT text, teacher-forced, so they overstate / misstate what happens on the model's
   own replies):
   | policy | accepted drafts per block | sequential tokens per step, all | agentic subset |
   |---|---|---|---|
   | P0 greedy walk | 3.007 | 0 | 0 |
   | P3 boosted DP, your mechanism (best beta 6, n_min 3; beta 1 gives +1.3%) | +4.1% | +2.5% | +5.1% |
   | P2 substitution: propose the chain outright when the match is >= n_min (held-out n_min = 16) | +9.5% | +4.9% | +10.4% |
   | P4e chooser between walk and chain (fitted tables) | +11.5% | +6.0% | |
   | P5 hindsight max(walk, chain) | +12.5% (n_min 16), +16.9% (n_min 3) | | |
   By match length (cap 16): n = 16: chain 5.87 accepted of 7 against the walk's 4.67 on those blocks (22.5% of all
   blocks; 75% of these chains are right for all 7); n = 12: 4.42 v 4.57; n = 8: 4.08 v 4.72; n = 5: 3.42 v 4.18;
   n = 3: 1.84 v 3.00. The lookup token is inside the top-16 of its slot 94% (slot 0) to 72% (slot 6) of the time.
4. The model's OWN greedy replies (5 fresh turns of the agentic analogue recorded tonight with the real weights, 1,100
   output positions; `research/b118/out_lookup.py`; records `/opt/dlami/nvme/okc/records/fresh1`, more turns are being
   recorded): a chain with a match >= 3 exists at 81.5% of output positions, >= 8 at 66%, >= 16 at 46%. Chain lead
   (how many of the next tokens it gets right): match 5-7: 4.95 of 7; 8-11: 5.75; 12-15: 5.08; 16-23: 5.61; 24-31:
   6.21; 32-63: 5.33. For matches >= 16 the chain is right for all 7 in 68% of positions, the mean lead with a
   horizon of 32 is 13.9, and P(lead >= 16) is ~50%. Per turn the share of positions with a match >= 16 runs from
   17% to 80%. The drafter's own acceptance at these positions is being replayed now (b115); on the judge it is ~3.0
   accepted drafts per step overall.
5. Old judge datum (Nov 12, stock kernels, 16 users): a 16-row verify block whose rows 8-15 were a lookup
   continuation raised tokens per step from 3.9 to 4.5, i.e. on the ~17% of steps where all 7 drafts were accepted
   the continuation was right for ~3.5 more tokens. So the judge's replies do have copy structure.
6. Bytes are solved without dropping a feature: `research/b114/patch-PL9q12s.diff` (381,832 B) is PL9q12 with 17,989 B
   of comment-only lines removed (AST and preprocessed kernel sources proven identical), tree
   `research/b114/tree-q12s`. None of your five files is touched by it. So the lookup piece may weigh up to ~12 KB,
   but smaller is better (every audit reads it).
</A_measurements>

<B_open_question_your_answer_first>
Before you build anything, write `ASTRA_NOTES/IDEAS-U5.md` (<= 500 words), your own view, not anchored on mine:
1. Given A.3-A.5, what is the largest gain this copy structure can give, by what mechanism, and what would you build
   if you had (i) until 15:00 UTC today, (ii) one more week? Arithmetic, not adjectives: tokens per verify step, cost
   per step at 1 / 4 / 32 users (a decode step is ~10.5 ms at 1 request, ~12 ms at 3.4, ~28 ms at 20; 8 extra verify
   rows cost about +15% of a step at 1 request, +10% at 4, +1% per request at 20).
2. What can go wrong with substitution that the screen cannot see (think about TP ranks, graph padding, sampling
   rows in the same batch, aborted / retracted / preempted requests, chunked prefill, page reuse, the first decode
   step after a cached-prefix later turn)?
Then continue with C without waiting for me. I will append my own view to the same file afterwards and we compare.
</B_open_question_your_answer_first>

<C_rebuild_spec>
Rebuild the piece in `wt-astra-dp` as "lookup substitution". The stock walk kernel and `selector_walk_triton` go back
to their PL9q12 text byte for byte.
C1. Remove the DP walk completely (`_selector_dp_walk_kernel`, `SGLANG_OPT_DFLASH_DP_WALK`, the `use_dp` / `lookup` /
    `boost` arguments, the `models/dflash.py` change).
C2. Keep: the request-local history ring beside `req_to_token`, the seeding at prefill (`_seed_lookup`, the bonus
    token write, the disaggregation hook) and `store_lookup` after the verify. I reviewed these line by line against
    `_commit_accept` / `prefix_lens` / `new_seq_lens` and found the positions right; fix only the
    `next_power_of_2` references (pass the padded width as a constexpr or use a literal).
C3. Search, parallel: the U4 kernel walks 128 tiles in one program per request, i.e. a serial loop on the latency
    path of every decode step (I estimate 60-250 us; a step is 10.5 ms). Make it a 2-D grid (request, tile) whose
    programs each reduce their tile to one key (match length m <= 16 in the high bits, position below it, latest among
    equal lengths wins, m >= 3) and `tl.atomic_max` it into `best[request]`; skip the 16-deep gather in tiles where no
    position matches the last token (cheap first pass). Measure and report the latency of the whole lookup (search +
    apply) at 1, 4, 16 and 32 requests with a full window, inside a CUDA graph and eager.
C4. Apply kernel (grid = requests), after the walk: decode `best` into a chain of 7 tokens, with LZ77-style
    self-extension when the continuation would run past the anchor (period p = anchor - match_end: token j >= p is
    chain[j - p]), so every match >= 3 yields 7 tokens; then, for a request whose match length is >= N_MIN, overwrite
    the walk's 7 proposed tokens with the chain; reset `best` to -1 for the next step (or reset it before the search,
    your choice, but it must stay correct if a step's walk does not run). Substitute ONLY when every row of the batch
    is greedy (compute that inside the graph from the sampler's staged greedy mask; the sampling accept path scatters
    q by candidate id and must never see a token outside the lattice). `q` / candidate outputs stay untouched.
C5. Placement: inside the draft CUDA graph as a tail hook that runs AFTER the sampler's hook
    (`make_draft_sampler_capture_hook`, worker ~:781) and writes into `self._draft_sampler.out` in place, plus the
    same call on the eager selector path after `_propose_selector_block`. No host readback, no per-step Python work
    beyond what PL9q12 does. Padded graph entries must do nothing (say how you know which entries are padding).
C6. Constants at module level in the kernel file: `N_MIN = 16` (I will set the final value from the replay; make the
    code correct for any value in 3..16), window `W = 16384` (make it one constant; I may raise it to 65536 or 131072
    once C3's latency is known: sequences on the judge reach ~86,000 tokens, so say what breaks above 16,384, if
    anything, e.g. key packing, memory = rows x W x 4 B with `--max-running-requests 32`).
C7. Switch: `SGLANG_OPT_DFLASH_LOOKUP`, default TRUE this time (the judge sets no environment; the candidate patch
    must have it on), and the piece must be a strict no-op when it is false.
C8. Tests in `ASTRA_NOTES/` (CUDA, judge image): search + apply against a brute-force Python reference on random and
    adversarial histories (periodic text, match at the window edge, ring wrap past W, history shorter than 3, anchor
    at position 0-2, padding rows, two requests sharing identical text, N_MIN at 3 and 16), store / seed round trip
    across the ring boundary, and a graph-replay test showing a changed history changes the next replay's output.
    All must pass with the command in A.1 before you report.
Report: files and bytes changed against `wt-codex-q12` (`diff -u` per file is how I read it), test output, measured
latencies, everything unverified, and anything in the spec you deliberately did differently and why. Do not touch any
file outside `wt-astra-dp`, no patch files in the serving root, no GPU work beyond the unit tests of A.1.
</C_rebuild_spec>
