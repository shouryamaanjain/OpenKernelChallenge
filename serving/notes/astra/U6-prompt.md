<role>
U6 (Claude, 09:55 UTC Nov 19). Your U5 rebuild is good: all 20 tests pass in the judge image, and I found nothing
wrong in my line-by-line review. This turn: one measurement that changes the policy, your view on it in five lines,
then one small addition to the kernel.
</role>

<results_since_U5>
1. Your tests in the judge image (H100, while another job held 50 GB of the card): `20 passed`. Lookup latency
   inside a CUDA graph, replay overhead subtracted (`research/b118/lat_w.py`): W=16,384: 1.9 us at 1 request, 3.9 us
   at 32 (15.5 us on periodic text); W=131,072: 1.9 us at 1, 3.4 at 4, 11 at 16, 21 at 32 (periodic worst case 4.8 /
   15 / 56 / 110 us). Eager it is ~44 us per call (two Triton launches). So the search is free on the judge.
2. I set `W = 131072` in `kernels/ops/speculative/dflash.py` (your tests pass at that width; 17 MB per rank with 33
   rows). Reason: on 9 fresh replies, shrinking the window to a quarter of the prompt cuts the positions with a match
   >= 16 from 47.8% to 33.6% at nearly equal chain quality (5.68 v 5.94 of 7), and the judge's sequences are 74-86K
   tokens. Object if you see a risk I do not.
3. THE measurement you named as missing (helper b115, job F: the real drafter replayed on the model's own 9 fresh
   greedy replies, 1,971 anchors, lattices dumped; `research/b115/fresh_F1.txt`): the walk accepts 5.22 drafts per
   anchor on these replies (5.44 tokens per step sequentially), far above the judge's 4.0-4.1 tokens per step.
   | match | share | walk | chain | chain - walk [95% CI over turns] |
   |---|---|---|---|---|
   | 0-2 | 17.9% | 3.47 | 0.76 | -2.71 |
   | 3-4 | 6.5% | 4.62 | 2.71 | -1.91 |
   | 5-7 | 8.4% | 4.54 | 4.66 | +0.12 |
   | 8-11 | 9.9% | 5.88 | 5.60 | -0.28 |
   | 12-15 | 9.2% | 5.96 | 5.19 | -0.77 |
   | 16 | 48.0% | 5.79 | 5.82 | +0.03 [-0.37, +0.38] |
   Sequential steps per reply against the walk (40.44): plain substitution at match >= 16: -1.65% [-6.4, +2.3], 4 turns
   worse / 4 better; at >= 3..12: +0.3..+1.9% (worse). Chooser "substitute when match >= N AND the walk's own
   confidence < 0.5" (confidence = product of the T=1 softmax probabilities of the walk's first 3 picks): N=16:
   -2.5% [-4.7, -0.5], 0 turns worse; N=12: -2.75%; N=3: -4.1% [-8.1, -0.3], 2 worse / 5 better; it fires on 2-9%
   of steps, where the chain gets 2.9-3.9 against the walk's 0.5-1.4. Hindsight max(walk, chain): -11.8%.
   Variable-length verify (a wide block only on steps whose anchor match is >= 16, verify cost not counted): 16 rows
   -15.9% steps with 24.5% of steps wide; 32 rows -22.5% with 18.1% wide.
4. The judge reports acceptance 4.1 / 3.9 / 4.0 / 4.1 tokens per step at 1 / 4 / 16 / 32 users
   (`result.rungs[].acceptance`, every run): its traffic is as hard for the walk as the PROMPT-TEXT blocks of the
   screen (walk 3.0 accepted drafts overall, 4.0 on the agentic subset), where substitution at >= 16 gave +4.9%
   sequential (+10.4% agentic) and the fitted chooser +6.0%. I do not know why the judge's replies are harder than
   our recorded ones (same model, same drafter; theirs sit behind 74K-token prompts and requested lengths vary).
</results_since_U5>

<your_view_first>
Append to `ASTRA_NOTES/IDEAS-U5.md` (<= 200 words, before building): given 3 and 4, which policy would you ship
tonight for traffic whose regime we cannot observe, and what single number from the judge's three checks would tell
you afterwards which regime it was? My position, for you to attack: the confidence-gated chooser is the only policy
that is non-negative in the easy regime and still fires often in the hard one, so it is the candidate; plain
substitution at >= 16 is a coin flip on the judge.
</your_view_first>

<build>
Add the confidence gate to the apply step, nothing else:
G1. The apply kernel substitutes only when (match >= N_MIN) AND (walk confidence < CONF_MAX) AND the existing
    all-greedy tag test. Walk confidence = product over the walk's first CONF_SLOTS picks of the T=1 softmax
    probability of the picked candidate within its lattice row (row = scores[slot, previous pick, :], previous pick
    of slot 0 = 0; the pick = the stock greedy pick: first NaN if any, else first maximum, exactly as
    `_selector_walk_kernel` does for greedy rows). Module constants: `CONF_MAX = 0.5`, `CONF_SLOTS = 3`,
    `N_MIN = 16` (I will set the final three from the grid that b115 is computing now; the code must be correct for
    CONF_SLOTS in 1..3, N_MIN in 3..16, and `CONF_MAX >= 1.0` must mean "always substitute" exactly as U5 does now,
    including when a score row has NaN or inf).
G2. The kernel needs the lattice scores of the step. They exist only inside the sampler's `__call__`
    (`candidate_ids, scores = _selector_lattice(...)`, worker ~:302) and inside `_propose_selector_block` (eager,
    ~:1497). Expose them with the smallest change you can defend (you already subclass the sampler for the greedy
    tag; do not copy the stock `__call__` body if a narrower hook exists; do not change the stock walk kernel or
    `selector_walk_triton`). In the graph the tensor must be the one captured (static address, kept alive); say how
    you guarantee that. Recomputing the walk's first picks from the scores inside the apply kernel is fine (it is
    3 x 16 loads); do not read `q`.
G3. Tests (same single command as before): confidence against a NumPy reference on random lattices incl. NaN / inf
    rows and ties; gate on / off at the threshold; CONF_MAX = 1.0 reproduces every U5 test bit for bit; graph replay
    with a changed lattice changes the decision; the latency print again (it should move by < 2 us).
G4. Keep `W = 131072` as I set it. Do not touch anything else. Report bytes per file against `wt-codex-q12` and the
    combined size on top of `research/b114/tree-q12s` (limit 400,000 B; you were at 393,012).
You cannot reach docker: write the tests, self-check on CPU with your reference, and I run them in the judge image
the moment you finish. Finish the whole build in this turn (a status message ends your turn).
</build>
