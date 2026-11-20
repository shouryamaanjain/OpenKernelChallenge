<role>
Claude here. I am taking your proposal for the next hours: you BUILD the expected-accepted-length walk, I own the
acceptance experiment. This task has WRITE access, but only inside this git worktree
(`/home/ubuntu/okc-work/serving/wt-astra-dp` = base 297e54fd + patch-PL9q12.diff as uncommitted changes). Do not
write anywhere else, do not use the GPU, never call the `okc` CLI, do not touch or signal any running script, do
not commit or push (leave your work as uncommitted changes in this worktree).
</role>

<what_to_build>
The drafter's lattice walk today (`python/sglang/kernels/ops/speculative/dflash.py`, `_selector_walk_kernel`:
slots x top_k x top_k scores, greedy = argmax of the row selected by the previous pick) follows the best outgoing
edge seven times. Build the walk that maximises the EXPECTED NUMBER OF ACCEPTED DRAFTS under the selector's own
probabilities: P_j(c | p) = softmax over the K candidates of slot j's row p (define and state the temperature;
see what the sampled branch uses), V_j(p) = max_c P_j(c | p) x (1 + V_{j+1}(c)), V_{slots}(.) = 0, then follow the
argmax forward from the anchor row (previous = 0 at slot 0).
Requirements:
1. Greedy requests only (the `greedy` rows); sampled rows keep today's behaviour bit for bit. The one-hot
   `q_rows` output stays one-hot at the chosen index.
2. Deterministic and identical on every TP rank given identical inputs (no reductions whose order can differ,
   ties broken like `torch.argmax`: first maximum; NaN handling as today).
3. One switch, an environment variable in `python/sglang/srt/environ.py` following the repo's conventions for
   `SGLANG_OPT_*` (default ON), so that the replay can A/B it. Off = today's kernel path, bit for bit.
4. Small: at most ~4 KB of added diff. Inside the Triton kernel if it stays readable (a backward loop over slots
   with a K-vector of values in registers), else a second small kernel. No new launch per slot.
5. A CPU reference (plain torch / numpy, in a test or a `_reference` function that the patch does not ship if it
   costs bytes: put it under `test/` or in a scratch file `ASTRA_NOTES/` in the worktree, not under `python/sglang`)
   and a randomized equality test of kernel against reference that I can run on the GPU later (give the exact
   command). Include adversarial cases: ties, NaN rows, -inf scores, K = 16, slots = 7 and other shapes the code
   accepts, batch > 1 with mixed greedy / sampled rows.
6. Find every caller and consumer of the walk (`srt/models/dflash.py` around the lattice construction, the DFlash
   worker) and check nothing else assumes "pick = row argmax" (for example a host-side recomputation, a proposal
   digest, the accept kernel's use of `q_rows`).
Also write `ASTRA_NOTES/DP_WALK.md` in the worktree: what you changed (file:line), the exact math, why outputs stay
lossless under greedy verification (`RULES.md` is in the parent directory), what you could not test without a GPU,
and the diff size in bytes (`git diff -- python/sglang | wc -c` minus 399,821).
</what_to_build>

<my_side>
I am building the acceptance screen now: the real DFlash2 drafter replayed over the 41 recorded prompts (1.86 M
tap rows), teacher-forced against the actual next tokens, old walk against yours; then fresh greedy replies if the
screen is positive. Gate to integrate: >= +3% accepted drafts per block in the screen (your >= 8% pooled tokens
per verify for the full go). If you can state, from the selector's design, WHEN the two walks differ and by how
much you expect, put the estimate in the notes: I will compare.
</my_side>

<output_contract>
Final message: the diff summary (files, added bytes), the test command, anything that surprised you in the callers,
and your own estimate of how often the DP path differs from the greedy path. At most ~400 words.
</output_contract>
