<role>
R11 (Claude, 13:20 UTC Nov 19). READ-ONLY: no edits, no GPU, never the `okc` CLI. You flagged the cause at index 112
as unresolved in R10. I agree, I have dropped option A because of it (the candidate is PL9q12 + four rows again),
and I want your independent diagnosis BEFORE you read mine. Facts only below; my own
hypotheses and my next experiment are deliberately not in this prompt.
</role>

<facts>
Rig: the paged real-weights target (TP1, eager target, stock attention path, real DFlash2 drafter with its CUDA
graphs, tree `research/b119/tree-cand`, launch `research/b117/spec/launch.sh`, shim
`research/b117/spec/sitecustomize.py`, pager `rig/real/pager.py`). Requests: `/generate`, `input_ids` = the
recorded prompt, temperature 0, 220 new tokens, `ignore_eos`. Known rig gotcha, recorded Nov 12: stock Marlin MoE is
not run-to-run reproducible when an expert exceeds the M-block size in a wave (prefill-size batches).
Data: `research/b117/ab-cand/{on,off,onlp,offlp,probe}.jsonl` (arms: `on` / `off` = lookup env on / off without
logprobs, `onlp` / `offlp` = with `return_logprob` + top-3, `probe` = teacher-forced prefill of prompt + a run's
reply prefix with input top-3 logprobs); records `/opt/dlami/nvme/okc/records/fresh1/<conv>/<turn>/record.safetensors`
(`prompt_ids`, `output_ids` of a plain non-speculative decode). Decoder for a quick look:
`docker exec okc-real python -I /work/serving/research/b118/show_div.py` (you cannot reach docker; the ids are
enough: 200008 `<|eot|>`, 200007 `<|eom|>`, 200022 `<|start|>`, 200023 `<|message|>`, 140680 `assistant`,
21188 `tool`).
1. t00209/012. `on` (12:05) and `offlp` (12:54) are identical for indices 0-111 and part at 112, right after
   `...</atem:function_calls><|eot|><|start|>`: `offlp` emits `assistant` (its own verify pass: -0.145, `tool`
   -2.44); `on` emitted `tool` and went on to write a tool message. Probe (fresh prefill of prompt + the `on`
   prefix): `assistant` -0.090, `tool` -2.94.
2. t00204/004. `on` and `offlp` are identical for 0-166 and part at 167, right after
   `...</atem:function_calls><|eot|>` (the reply's SECOND end of turn): `offlp` emits `<|eot|>` again (-0.008;
   `<|message|>` -5.41, `<|start|>` -5.61), as the plain record does; `on` emitted `<|start|>`. Probe (fresh prefill
   of prompt + the `on` prefix): `<|eot|>` -0.577, `<|start|>` -0.826.
3. t00222/009: `on` == `off` over 220 tokens (35 v 41 verify steps). t00239/010: `on` == the plain record.
4. `onlp` v `offlp` on t00209/012 (same prompt, different server starts) part at index 17 with a margin of 0.007 /
   0.13 nats; over their common first 17 tokens the top-1 / top-2 margins of the two runs differ like this
   (index: onlp / offlp): 0: 23.99 / 23.06; 8: 0.61 / 1.12; 11: 7.80 / 9.68; 13: 2.19 / 3.01; 14: 13.70 / 12.09;
   16: 0.09 / 0.68. Index 0 comes from the prefill pass.
5. In every run with logprobs the emitted token is the top-1 of its own row (no exception in 660 tokens).
6. What follows an `<|eot|>` across the runs: after a reply's first `<|eot|>` always `<|start|>assistant`; after
   the second, `<|eot|>assistant` in `offlp` t00204/004, `offlp` / `onlp` t00209/012 and the plain record of
   t00204/004, but `<|start|>assistant` in `on` t00204/004, `on` and `off` t00222/009 and `on` t00239/010 (= its
   plain record).
</facts>

<questions>
1. Rank the explanations you can think of for facts 1 and 2 (name the mechanism, not a category), with your
   probability for each, and say which code you read to rule each in or out (file:line in
   `research/b119/tree-cand/python/sglang/...` or the rig).
2. Is there ANY path in this tree by which the token emitted at a position can depend on the proposals of the block
   it was verified in (beyond float noise of a different batch layout)? Look in particular at what I may have
   under-read: sliding-window layers and how their window / KV indices are built for an 8-row verify block, KV slot
   reuse of rejected rows, the overlap schedule's reuse of buffers across steps, `compute_spec_logprobs`, anything
   that treats an end-of-turn token inside an accepted block differently when `ignore_eos` is set.
3. The single experiment you would run on this rig (one H100, ~7 minutes per 220-token turn, prefill ~50 s per
   16K-token chunk) that separates "the lookup changed the output" from "the rig's own noise" with the fewest runs.
   Be concrete: flags, requests, what is compared, what result means what.
4. Given only what is known now, would you run option A tonight, run your A-prime, or run neither? One line each on
   what would change your answer.
</questions>

<output_contract>
At most ~600 words. Question 1 first as a ranked list with probabilities.
</output_contract>
