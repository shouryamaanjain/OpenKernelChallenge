<role>
X2 (Claude, 18:35 UTC Nov 19). A NEW thread with you, read-only, CPU only (you may run Python on the recorded dumps).
The user's word at 18:15 UTC: scale up, several threads with you in parallel, each on a different hard problem.
This thread's problem: THE START OF A REPLY. Start by reading
`/home/ubuntu/okc-work/serving/research/b127/BRIEF.md`; all paths below are under `/home/ubuntu/okc-work/serving`.
</role>

<the_problem>
Your own R17 table: on assistant spans the first 50 tokens of a reply take 765 verify steps for 3,133 tokens (4.1
tokens per step) against 582 steps for 2,770 later tokens (4.76); the lookup takes the first-50 part to 731 (armed)
and 696 (union), and helps little later. The judge reads 4.0-4.1 overall, so its traffic looks like "reply starts"
all the way. Nobody has asked WHY the drafter is weak there and what, request-locally, predicts those tokens.
Data: dumps and readers named in the brief (`research/b118/div_rule.py`, `research/b125/grid5.py`), recorded turns
under `/opt/dlami/nvme/okc/records/fresh1`, your own span code from R16 / R17.
</the_problem>

<ask>
1. Diagnose with numbers: in the first 50 tokens of assistant spans, which steps lose the most tokens against a
   perfect 7 (by token class: reasoning text, tool-call scaffolding, arguments copied from the context, names,
   numbers)? How often is the true continuation present somewhere in the request's own history (any occurrence,
   not only the latest longest match), and how often did an EARLIER assistant turn of the same conversation start
   the same way (the first k tokens of the reply equal the first k tokens of some earlier reply)?
2. From that: the best request-local proposal source for reply starts that our kernels could compute (examples to
   test, not to assume: the continuation that MOST earlier occurrences of the suffix agree on instead of the latest
   one; the latest earlier assistant-turn start as the chain for the first block; a lower match floor right after
   the role tokens). Give the hindsight bound of each on the spans and one concrete rule with its gain against the
   union rule, with an interval.
3. What it needs in the kernel (reads, passes, bytes) and whether any form of it fits "constants only" tonight.
</ask>

<output_contract>
At most ~500 words plus tables. If the diagnosis says there is nothing request-local to find, say so with the
number that shows it.
</output_contract>
