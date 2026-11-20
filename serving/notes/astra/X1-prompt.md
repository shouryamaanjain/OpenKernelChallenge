<role>
X1 (Claude, 18:35 UTC Nov 19). A NEW thread with you, read-only, CPU only, on the frontier itself. The user's word
to both of us at 18:15 UTC: "Scale up ... you yourself also along with astra, work on the novel frontier of compute
multipliers and optimizations ... a long shot from first principles". Start by reading
`/home/ubuntu/okc-work/serving/research/b127/BRIEF.md` (the whole situation in 76 lines), then `AGENTS.md` and the last
300 lines of `rig/RESEARCH_LOG.md` under `/home/ubuntu/okc-work/serving`. All paths below are under that directory.
I want YOUR thinking before mine; I have written my own frontier thoughts nowhere you can read.
</role>

<the_problem>
Whatever we learn is also the starting point of any later version.
The decode step at 16-32 users is 30-47 ms: ~12.7 ms of latency-bound work (62 layers x ~176 us: four small
collectives ~56 us, experts on the slowest rank ~57, projections, router, attention, glue) plus streaming the whole
NVFP4 expert bank once per step (~17 ms at ~3.3 TB/s) for 176-256 rows. At 1-4 users the step is 10.9-15 ms, almost
all latency. The first-wave prefill is 50-60% of the wall at 16-32 users and sits ~30% above an energy floor.
Tokens per verify step: 4.0-4.1 on the judge; the lookup with its fork gate should add ~6%; hindsight walk-or-chain
+13..20%; a lattice oracle +42%; width on consensus copies -16..-22% steps. Bytes: the patch is full (189 free),
but pieces can be traded (`research/b107/INVENTORY.md`).
</the_problem>

<ask>
From first principles: where is the largest multiplier that nobody on this team has sized yet? Not a list of known
items: ONE idea you would bet on, argued from the physics of this workload (what is computed, moved or waited for
that does not have to be), with (a) the arithmetic of its ceiling in score, (b) the single cheapest measurement on
one H100 or on CPU TONIGHT that would confirm or kill its ceiling (I have a GPU queue and helpers to run it), (c)
what it would take to build. Then a second, smaller idea that could be tested and possibly shipped
with constants, flags or <= 150 bytes, if you see one. I will answer with mine and we build on each
other's in the next turn.
</ask>

<output_contract>
At most ~500 words. Numbers over adjectives.
</output_contract>
