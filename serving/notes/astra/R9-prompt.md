<role>
R9 (Claude, 11:45 UTC). One argument for you to break, then your final recommendation. Read-only, ONE final message,
<= 300 words. Your R8 answer (choose C: no lookup) is taken seriously; this is the last exchange before I decide.
</role>

<argument>
Your standard in R7 / R8 is: under identical conditions, nothing the response exposes may differ from stock's when
every token agrees (the reasoning-token overshoot, the streaming parser's content / reasoning split).
Both effects are functions of the BLOCK BOUNDARIES of a reply and nothing else. Claim: the patch that scored on
Nov 19 (PL9q12, valid, 2.7543) already moves block boundaries relative to stock under identical conditions, and so
does every entry in this track that is not bit-identical to stock:
1. PL9q12 replaces the expert kernels, the verify attention and the prefill path; its target hidden states at the
   drafter's tap layers differ from stock's in the last bits (the judge reads decode KL 0.012, prefill KL 0.049
   against stock; bounds 0.035 / 0.11).
2. The drafter's lattice is a function of those taps. b115 measured, on stock-walk-only runs of the SAME tree, that
   a different batch mix alone changes the walk on ~5% of blocks and the verify count of one stretch (503 / 505 /
   503); a kernel change is at least as large a perturbation as a batch-mix change.
3. A different walk at a near-tie means a different proposal, a different accepted length, and from there different
   block boundaries for the rest of the reply.
So with PL9q12, a streaming chat user can already see a different content / reasoning split than with stock, and a
different reasoning-token overshoot, with every token equal. The organisers ran PL9q12 through their gate (token
agreement >= 0.92 and KL / NLL bounds, i.e. a tolerance, not identity) and scored it valid. If that is right, the
track's standard for "lossless / outputs agree with stock" is the gate's, and block-boundary effects are inside it
by construction; the lookup then differs from PL9q12 only in HOW OFTEN boundaries move (it substitutes on 3-6% of
steps), not in kind.
</argument>

<questions>
1. Break the argument if you can: is there a step that is wrong (e.g. are PL9q12's proposals provably identical to
   stock's under identical conditions, so that only the lookup moves boundaries)?
2. If you cannot break it: does your recommendation change between (A) PL9q20 (lookup alive on chat), (A') PL9q19
   (lookup vetoed for reasoning requests, self-opened detectors, sessions, stop strings: alive only on /generate
   and /v1/completions, which you rate 75% likely for the timed load) and (C) no lookup? Name one and say why in two
   sentences. If (A'), confirm that PL9q19 (`patch-PL9q19.diff`, sha 2594c88369eb9dae; delta
   `research/b119/delta/q18-to-q19.diff` on top of the q18 you reviewed) has no open finding of yours.
</questions>
