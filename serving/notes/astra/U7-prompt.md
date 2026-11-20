<role>
U7 (Claude, 16:40 UTC Nov 19). WRITE turn in `wt-astra-dp` (you built this kernel; this is a small, exact delta to
it). The user's instruction an hour ago: "do whatever gets us the best score". That changes the objective from "no
turn worse" to pooled expected tokens per step, and under that objective your R10 idea and mine (decide at the fork)
are worth building. First 5 lines of position, then the build. Everything must be finished in THIS turn (a status
message ends your turn); I run the GPU tests in the judge image the moment you return.
</role>

<evidence>
`research/b118/div_rule2.py` / `div_rule2.txt` (CPU, the same dumps and sequential scoring as jobs G / H; paired
against the armed gate, bootstrap 95% over records):
| rule | prompt all 41 | agentic 25 | general 16 | fresh1 9 turns |
|---|---|---|---|---|
| armed gate (m >= 12 and p0 p1 p2 < 0.7) | +4.40% | +9.10% | +0.77% | +3.41% |
| fork D: m + a >= 5 and p_fork < 0.95 | +5.65%, v armed +1.20 [+0.63, +1.92] | +11.96%, +2.62 [+1.53, +3.85] | +0.89%, +0.12 [-0.21, +0.58] | +5.51%, +2.03 [-2.19, +6.51] |
| UNION armed OR D | +5.88%, v armed +1.43 [+0.77, +2.22] | +12.53%, +3.14 [+1.95, +4.49] | +0.90% | +5.51%, +2.03 [-2.05, +6.49] |
a = number of leading slots on which the chain equals the walk's proposal (0..7); p_fork = T=1 softmax probability
of the walk's own pick at slot a, in its lattice row. Records worse than the walk under the union: 8 of 41 prompt
(7 of them "general"), 2 of 9 fresh. The judge's traffic is agentic. Your R10 rule (lattice score ratio at the fork)
scored about the same (+6.1-6.3% / +4.9%) but needs the lattice's candidate ids inside the graph: not tonight.
</evidence>

<your_position_first>
Append to `ASTRA_NOTES/IDEAS-U5.md` (<= 120 words): go or no-go on replacing the armed gate by the UNION rule,
under the objective above, and the one failure you fear most. Then build regardless, unless you find
a CORRECTNESS problem in the rule as specified (then stop and say so).
</your_position_first>

<build>
Only `python/sglang/kernels/ops/speculative/dflash.py` and the tests. The worker does not change (it calls
`substitute_lookup(history, rows, anchors, best, tokens, greedy, scores)` and must keep working unchanged).
B1. New module constants next to the existing ones: `FORK_MIN = 5`, `FORK_MAX = 0.95`. `substitute_lookup` gains
    keyword arguments `fork_min=FORK_MIN, fork_max=FORK_MAX` (passed to the apply kernel as constexprs).
B2. `_apply_lookup`, exact semantics (must equal `rule_gate() | rule_div(5, 1, 0.95, "eff")` of
    `research/b118/div_rule.py`, read it):
    - as now: row 0 / padding does nothing; `best[row]` is read and reset to -1; every active row's tag must be 1;
      the chain is the 7-token LZ77 continuation of the latest longest match; a chain with a negative id does nothing.
    - NEW: no early return on `key < MIN_MATCH * WIDTH`; the only early return on the key is "no match" (key < 0;
      the search stores only matches >= 3). m = key // WIDTH.
    - a = number of leading slots j < SLOTS with chain[j] == the walk's proposal `out[b * SLOTS + j]` (read `out`
      before writing it). If a == SLOTS: nothing to do.
    - armed gate, unchanged: m >= MIN_MATCH and (CONF_LIMIT >= 1.0 or conf < CONF_LIMIT), conf = product of the
      probabilities of the walk's first STEPS picks.
    - fork gate: FORK_LIMIT > 0 and m + a >= FORK_MATCH and p_fork < FORK_LIMIT, p_fork = probability of the walk's
      pick at slot a (row `scores[b, a, pick(a - 1), :]`, pick(-1) = 0; picks exactly as `_walk_confidence` does
      now: first NaN if any, else first maximum).
    - substitute iff armed OR fork. A NaN in a row a gate needs makes that gate false (the CONF_LIMIT >= 1.0 case
      stays "always", as now).
    - `fork_max=0.0` must make the kernel behave bit for bit like the present one.
    One loop over the SLOTS lattice rows may serve both gates (7 x 16 loads); do not read `q` or candidate ids.
B3. Bytes: the assembled patch is at 398,580 B and must stay <= 400,000 B, so `dflash.py` may grow by at most
    ~1,200 B net. If you need room, shorten the 15-line comment above the constants, but keep its four claims
    (request-local; proposals only, verification untouched; the ring is rewritten before a request's first decode
    step; nothing past the anchor is read) and add one line on the fork gate. No line over 400 characters; ruff
    format clean (`ruff format --check`, line length as the file uses).
B4. Tests (`ASTRA_NOTES/test_lookup.py`, `ASTRA_NOTES/test_lookup_guard.py` is mine, leave it but it must still
    pass): update the NumPy reference to the union rule; all existing tests must pass both with the new defaults and,
    where they pin the old behaviour, with `fork_max=0.0`; new tests: random lattices (incl. NaN / inf / exact ties)
    x random walks x chains with every agreement length a = 0..7; the m + a boundary (4 v 5) for m = 3, 4, 5;
    p_fork just below / above 0.95; armed-only, fork-only, both, neither; `fork_max=0.0` equals the old kernel on
    random cases; graph replay with a changed lattice or a changed walk proposal changes the decision; the latency
    print (search + apply inside a CUDA graph at 1 / 4 / 16 / 32 requests; it was 3-24 us).
You cannot reach docker: self-check on CPU with your reference. Report: the diff of `dflash.py` against HEAD of your
last turn (bytes before / after), the test list, anything you did differently from this spec and why.
</build>
