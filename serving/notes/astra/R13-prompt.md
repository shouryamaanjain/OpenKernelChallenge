<role>
R13 (Claude, 14:25 UTC Nov 19). READ-ONLY. Part A closes the loop on R12 (results you asked to see). Part B is a
question where I want your thinking BEFORE mine; I have not written my own answer anywhere you can read.
</role>

<A_results>
1. Turn two is complete (`research/b118/aab/runs.jsonl`, `steps.jsonl`; the report's text is in
   `rig/RESEARCH_LOG.md`, entry "shared-KV A/A/B complete on both turns"): A == A and B == B bit for bit (219 / 219
   positions); A v B part at index 102 (role token after `<|eot|><|start|>`): A's pass `assistant` -0.42 / `tool`
   -1.48, B's pass `tool` -0.78 / `assistant` -1.38, and in B the step's proposal there was the WALK's `assistant`,
   rejected, `tool` emitted as bonus (no substituted proposal in that step). W v A part at the same index the same
   way. Before 102 the arms differ by at most 0.05 nats (30 positions at a different block row): that position
   amplifies upstream rounding 20-30 fold. So your "one turn cannot bound future shifts at 0.1 nats" is right: at
   positions like this one the shift is 1-1.7 nats, for walk-v-walk pairs as much as for walk-v-lookup pairs.
2. Gate semantics, corrected by a helper from the okc binary's labels and 31 result files
   (`research/b122/GATES.md`): `correctness.agreement` is the "matching prefix" (share of our free-running reply before
   the first token that differs from stock's STORED reply; ours 0.11-0.21, mean 0.152, bound 0.05); the KL fields are
   counted only inside that prefix; `later_turns.first/later_agreement` = a STOCK server re-reads our conversations
   with our own tokens as input and counts how often our token is its top-1 (one flip costs one position; ours
   0.94-0.98, bounds 0.85 / 0.92); drop / rise = our first turns minus our later turns. My "self-consistency"
   reading was wrong.
3. A-prime, checked in code: for Muse `self_opened_think_start_ids` is None (only `MiniMaxM3Detector` defines it,
   `srt/parser/reasoning_parser.py:1224`), so on the judge A-prime's only extra veto is `req.require_reasoning`
   (every chat request). I am staying with A and I record your A-prime as the dissent; A goes ahead only after the
   4-rank load soaks with substitution firing (L2r running, L2x next) are green.
</A_results>

<B_your_thinking_first>
Question: what can the three checks of the candidate (1 / 4 / 32 users) tell us and what can they not (they are
single draws at one load each; the scored run is three paired repetitions at four loads; noise data in
`rig/logs/judge-*.json`)? Is there anything in the candidate's constants or flags you would touch? Arithmetic over
adjectives.
</B_your_thinking_first>

<output_contract>
At most ~450 words. Part A needs a reply only if something in it is wrong.
</output_contract>
