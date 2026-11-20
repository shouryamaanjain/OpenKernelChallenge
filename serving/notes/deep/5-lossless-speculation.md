# Lossless Fixed-8-Row Speculation for Agentic Muse Spark

## Executive Summary

- **Best First Patch**: Add request-local token-ID lookup and conservative, whole-step routing between retrieval and the existing DFlash2 proposal. This is the smallest credible experiment under your code-size, memory, no-training, and no-cross-request-cache constraints. There is no published measurement establishing its gain on your fixed-8-row Muse/H200 configuration.
- **Best Second Experiment**: Use retrieved continuations to influence the existing DFlash2 top-16 candidate lattice, then re-walk its pairwise selector after a changed predecessor. This is more defensible than blindly splicing a retrieved prefix onto an unchanged DFlash2 tail, but remains an unmeasured inference-time modification.
- **Keep The Count Straight**: Eight verification rows mean one current anchor plus seven proposed tokens. The maximum is eight newly committed completion tokens per cycle, not nine. Muse's published `acc_len` is completion tokens divided by verification steps. [executive_summary[0]] [48] [executive_summary[0]] [48]
- **Do Not Import Headline Speedups**: SuffixDecoding's 5.345x AgenticSQL result, SAM's hybrid gains, REST's code-generation gains, and Token Recycling's approximately 2x results use materially different drafting budgets, retrieval sources, models, or trees. None establishes a fixed-seven-proposal improvement over your existing DFlash2 baseline.
- **Acceptance Is Not The Objective**: In SuffixDecoding's AgenticSQL results, a hybrid tree raises mean committed tokens from 6.349 to 7.500 yet reduces speedup from 5.345x to 4.068x. Drafting and verification costs can outweigh better acceptance. [executive_summary[1]] [9] [executive_summary[1]] [9]
- **Your Greedy Head Optimization Mostly Exists Already**: SGLang v0.5.23 has a deferred-argmax path that avoids gathering full verification logits for eligible greedy batches. Audit whether your workload reaches it; do not budget a new multiplier for reimplementing it. [executive_summary[2]] [51] [executive_summary[2]] [51]
- **No General Early Target Exit Exists Here**: The first wrong proposal is known only after the target's final-layer prediction. Shortening an acceptance loop does not recover the already-executed 62-layer verification work. Confidence-based shorter verification is a separate experiment, and only eligible if eight rows is a maximum rather than an exact requirement.
- **The Large-Batch Ceiling Is Modest**: With 22% decode time at concurrency 32, doubling decode throughput yields only 1.124x whole-workload throughput. At concurrency 1-4, where decode is 40-55%, the same improvement yields 1.25-1.379x. These are conditional Amdahl calculations, not forecasts.
- **Protect Prefix Reuse And Exactness**: Runtime-width, bonus-token, sliding-window, draft-layout, and KV-cache bugs are more consequential than a small acceptance gain. Test proposal changes against the unmodified target sequence, including thinking, stop conditions, and subsequent-turn prefix reuse.

**Evidence labels:** **[M]** means measured and reported by the cited source, not independently reproduced here; **[S]** means documented behavior or an author statement; **[I]** means an inference, implementation proposal, budget, or conditional calculation. Your supplied timings and workload shares are treated as inputs, not external measurements.

## 1. Ranked Candidates And What Their Gains Would Actually Mean

### Recommended ranking

Code-size and memory figures below are **[I] engineering budgets**, not measured patches. They exclude existing target/draft weights and existing token histories. The candidates are alternatives or refinements, not independent multipliers to stack.

| Rank | Candidate and mechanism | Supporting evidence and its limits | Expected gain on your workload | Exactness condition | Incremental budget and insertion point |
|---|---|---|---|---|---|
| **1** | **Request-local lookup with whole-step routing.** Find a long matching suffix in the current request's prompt and committed output; use its next seven tokens only when the match is sufficiently unambiguous. Otherwise use DFlash2. | **[M]** SAM demonstrates useful retrieval/model routing on RTX A6000; SuffixDecoding demonstrates strong agentic repetition on H100. Neither measures fixed-8 DFlash2 on Muse. | **Unknown.** Can improve acceptance, save the draft-generation forward on selected cycles, or regress. Use the break-even equation below. | Verify all proposed tokens normally; commit only the longest target-matching prefix plus target correction/bonus. | **[I]** Approximately 4-8 KB of Python for a bounded hash/backoff prototype. Reuse CPU token history; only small proposal buffers on GPU. Patch block assembly in `DFlashWorkerV2`. |
| **2** | **Selector-aware fixed-width splice.** Allow retrieval-supported candidates to affect the existing top-16 lattice, then re-walk downstream pairwise edges. Keep seven proposals. | **[S]** DFlash2 already scores adjacent candidate pairs and walks a coherent path. Published selector ablations demonstrate selection headroom, but not retrieval-conditioned headroom on Muse. | **Unknown.** The 4.5- or 5.0-token scenarios below are planning targets, not predicted outcomes. | Retrieval chooses proposals, never acceptance. A changed tail is fully reverified under its actual new prefix. | **[I]** Approximately 2-6 KB beyond the lookup prototype if existing lattice interfaces are reusable; about 6-10 KB total. Reuse loaded selector tables, not new weights. |
| **3** | **Realign and recycle request-local token spans.** After a mismatch, find useful continuations elsewhere in the same request and repropose their token IDs under the corrected prefix. | **[M]** Token Recycling shows that rejected verification rows can contain useful candidate information. ReAnchor shows value in post-rejection reuse, but its extra drafting calls and trie verification violate your fixed-width design. | **Unknown.** Treat this as a source/routing refinement, not an established extra gain. | Never transplant rejected target KV as valid context. Reverify every realigned token. | **[I]** Approximately 3-8 KB, depending on alignment logic. Cap the span/index store. No additional target top-k extraction in the first prototype. |
| **4, conditional** | **Confidence-based prefix truncation.** Generate a block, verify only a shorter selected prefix using genuine runtime width. | **[S]** llama.cpp exposes DFlash2 selector-probability truncation. This establishes an implementation precedent, not a Hopper performance result. | **Unknown.** Fewer accepted tokens must be offset by a greater reduction in complete cycle time. Ineligible if eight rows is exact. | Preserve actual verification width, bonus prediction, positions, and SWA offsets; retain full target verification of the selected prefix. | **[I]** Approximately 2-6 KB only if installed kernels and graph paths already support the needed widths. Otherwise outside the small-patch constraint. |
| **Audit, not a new optimization** | Confirm that eligible greedy verification uses deferred/local argmax rather than full-logit gathering. | **[S]** Present in the pinned v0.5.23 worker. | **1.00x if already healthy.** Potential recovery only if an avoidable fallback is active. | Do not bypass grammar, penalties, logit adjustments, or requested logprobs. | **[I]** Small instrumentation patch; inspect `_can_skip_verify_logits` and the verification call. |

Grounding: SAM routing and measurements [1_ranked_candidates_and_what_their_gains_would_actually_mean[0]] [8] [1_ranked_candidates_and_what_their_gains_would_actually_mean[0]] [8]; DFlash2 selector [1_ranked_candidates_and_what_their_gains_would_actually_mean[1]] [17] [1_ranked_candidates_and_what_their_gains_would_actually_mean[1]] [17]; rejected-row reuse [1_ranked_candidates_and_what_their_gains_would_actually_mean[2]] [12]; ReAnchor's trie [1_ranked_candidates_and_what_their_gains_would_actually_mean[3]] [20]; truncation precedent [1_ranked_candidates_and_what_their_gains_would_actually_mean[4]] [7] [1_ranked_candidates_and_what_their_gains_would_actually_mean[4]] [7]; pinned greedy fast path [1_ranked_candidates_and_what_their_gains_would_actually_mean[5]] [51] [1_ranked_candidates_and_what_their_gains_would_actually_mean[5]] [51].

### Use complete-cycle time, not verification time alone

Let:

- `C` = newly committed completion tokens per verification cycle, including correction/bonus;
- `m` = accepted draft proposals, so `C = 1 + m`, with `1 <= C <= 8`;
- `T` = complete cycle time: drafting, target verification, acceptance, necessary KV maintenance, and bookkeeping.

**[I]** Then:

`Decode speedup = (C_new / C_base) * (T_base / T_new)`

`Whole-workload speedup = 1 / (1 - d + d / Decode speedup)`

Here `d` is the baseline decode fraction at the concurrency being measured. For the same logical workload on the same eight GPUs, this is also the relative improvement in logical total tokens/s/GPU. Speculative tokens that are discarded do not enter the numerator.

**Important ambiguity:** your approximately four accepted tokens must be reconciled with the metric definition. If four means `C`, the acceptance-only ceiling is `8/4 = 2x`. If four means matched proposals `m`, then `C = 5` and that ceiling is only `8/5 = 1.6x`.

Your 12 ms is stated as **verification** time. It must not silently be treated as complete-cycle time. The following table uses 12 ms as a transparent proxy solely to illustrate sensitivity:

| Conditional scenario, not a forecast | `C_new` | Complete `T_new`, assuming `T_base = 12 ms` | Decode speedup | Whole gain at `d=22%` | Whole gain at `d=40-55%` |
|---|---:|---:|---:|---:|---:|
| Modest acceptance improvement, 50 us added overhead | 4.5 | 12.05 ms | 1.120x | 1.024x | 1.045-1.063x |
| Larger acceptance improvement, same overhead | 5.0 | 12.05 ms | 1.245x | 1.045x | 1.085-1.121x |
| Shorter verification loses some acceptance | 3.8 | 11.00 ms | 1.036x | 1.008x | 1.014-1.020x |
| Acceptance-only ceiling, unchanged cycle time | 8.0 | 12.00 ms | 2.000x | 1.124x | 1.250-1.379x |

**[I]** At a 12 ms complete-cycle baseline, 50 us of extra lookup overhead requires `C_new > 4.0167` merely to break even. Conversely, losing 5% of committed tokens requires saving more than 5% of cycle time.

For lookup cycles that bypass draft generation:

`T_new = T_base - avoidable draft-generation cost + lookup cost + additional maintenance`

Do **not** subtract target-feature projection or draft-context/KV maintenance that is still needed for later DFlash2 cycles. Also, fixed row count does not imply fixed target time: changed proposals can change the MoE expert union and routing distribution. Measure `C` and `T` together.

## 2. What The Retrieval Literature Supports

### Retrieval families and compatibility

| Family | Retrieved information and index | Fit to your constraints |
|---|---|---|
| **Prompt lookup / n-gram / ANPD** | Token-ID patterns initialized from the prompt and updated from committed generation; longest-match or multi-level backoff. | **Best prototype fit.** No training or external corpus is necessary. Keep the lookup request-local and cap the result at seven proposals. |
| **REST / suffix array** | Exact suffix matching against a prebuilt datastore, followed by frequency-based trie construction and tree verification. | The matching idea is reusable, but the published external datastore and approximately 64-node verification design are not your deployment. A dynamic request-local suffix array also needs an update/rebuild policy. |
| **SuffixDecoding / suffix tree** | Prompt/current-request matching plus a global tree of previous outputs; frequency-based continuation selection and adaptive speculation length. | Relevant evidence for agentic repetition. Published global-history and variable-length benefits cannot be assumed for request-only fixed-8 use. |
| **SAM-Decoding** | A dynamic suffix automaton for the generating sequence and a static automaton for a corpus; match-length-based routing to an auxiliary drafter. | Strongest precedent for efficient longest-suffix matching and hybrid source arbitration. A full SAM implementation is less attractive than a small hash prototype under a roughly 10 KB patch budget. |
| **Token Recycling** | A token-to-top-k-next-token adjacency table, refreshed from verification outputs, including rejected rows. | Training-free, but its published approximately 80-node tree is not fixed seven-proposal drafting. Extracting target top-k can add work to your existing argmax-only path. |

Sources: ANPD [2_what_the_retrieval_literature_supports[0]] [16] [2_what_the_retrieval_literature_supports[0]] [16]; REST [2_what_the_retrieval_literature_supports[1]] [15] [2_what_the_retrieval_literature_supports[1]] [15]; SuffixDecoding [2_what_the_retrieval_literature_supports[2]] [9] [2_what_the_retrieval_literature_supports[2]] [9]; SAM [2_what_the_retrieval_literature_supports[3]] [8] [2_what_the_retrieval_literature_supports[3]] [8]; Token Recycling [2_what_the_retrieval_literature_supports[4]] [12] [2_what_the_retrieval_literature_supports[4]] [12].

**[S] Complexity distinction:** SAM's amortized O(1) update/state-transfer result is per generated token; it does not make emitting an arbitrary-length draft free. Index construction is linear in source length. Suffix-array matching, suffix-tree traversal, and a bounded hash lookup have different constants and update costs. None supplies a measured H100 latency for your proposed request-local implementation. [2_what_the_retrieval_literature_supports[3]] [8] [2_what_the_retrieval_literature_supports[3]] [8] [2_what_the_retrieval_literature_supports[3]] [8]

### Positive case study: SAM's hybrid routing

**[M]** On Vicuna-7B, greedy FP16, batch one, an RTX A6000 48 GB and 20 CPU cores, SAM reports:

| Method | Mean accepted tokens | Tokens/s | Speedup over AR |
|---|---:|---:|---:|
| SAM | 2.30 | 69.37 | 1.84x |
| Token Recycling | 2.83 | 69.65 | 1.84x |
| SAM + Token Recycling | 3.03 | 85.73 | 2.27x |
| EAGLE-2 | 4.36 | 90.14 | 2.38x |
| SAM + EAGLE-2 | 4.62 | 97.56 | 2.58x |

The last comparison is approximately 8.4% additional throughput in that table. The paper reports 3.28-11.13% additional speedup over EAGLE-2 across evaluated backbone sizes. Its default draft budget is 40, and 16 for code, not your seven proposals. [2_what_the_retrieval_literature_supports[3]] [8] [2_what_the_retrieval_literature_supports[3]] [8] [2_what_the_retrieval_literature_supports[3]] [8]

**[M] Source restriction matters:** removing the static SAM reduces the reported SAM result from 69.37 to 61.93 tokens/s and from 1.84x to 1.64x. The static corpus contains 22,438,527 tokens and occupies 1.5 GB. The repository itself warns that its Vicuna-derived static data can mismatch larger models. [2_what_the_retrieval_literature_supports[3]] [8] [2_what_the_retrieval_literature_supports[3]] [8] [2_what_the_retrieval_literature_supports[5]] [33]

**[I] Interpretation:** this supports trying source arbitration. It does not establish a per-position DFlash2 splice, nor an expected gain after removing the corpus and reducing verification to eight rows.

### Negative case study: more acceptance, less speed

**[M]** The SuffixDecoding paper's main comparison uses Llama-3.1-8B-Instruct on one H100 at batch one. Its AgenticSQL results include:

| Method | Mean committed tokens/step | Speedup over vanilla |
|---|---:|---:|
| Suffix, linear | 6.349 | 5.345x |
| Suffix, tree | 6.236 | 5.175x |
| Hybrid with EAGLE-3, tree | 7.500 | 4.068x |
| Hybrid with EAGLE-3, linear | 7.262 | 3.799x |
| Token Recycling | 3.169 | 2.710x |
| Prompt lookup | 2.373 | 2.105x |

The hybrid tree increases mean committed tokens by approximately 18.1% over linear suffix drafting while delivering approximately 23.9% less throughput relative to that method. [2_what_the_retrieval_literature_supports[2]] [9] [2_what_the_retrieval_literature_supports[2]] [9] [2_what_the_retrieval_literature_supports[2]] [9]

**[S]** This hybrid selects the drafting source at the decoding-step level using the suffix proposal score. It is not a fixed-position mixture of retrieval and model predictions. The paper's ablation also finds that the global previous-output tree beats the request-local tree on every AgenticSQL task except Combine, which heavily copies proposed SQL already in context. [2_what_the_retrieval_literature_supports[2]] [9] [2_what_the_retrieval_literature_supports[2]] [9]

**[I] Interpretation:** SQL Combine is the closer analogy to your allowed source regime. The overall 5.345x result is not a defensible prediction for a request-local DFlash2 hybrid.

### Engine support is not interchangeable

- **[S] vLLM:** the latest developer-preview suffix documentation describes GPU execution, async scheduling, request-local matching, and a default shared one-million-token response corpus. It explicitly says to set `suffix_decoding_corpus_tokens: 0` where requests must not influence each other. A separately inspected source implementation instead imports Arctic's CPU cache. Treat these as version-specific implementations, not one portable API. [2_what_the_retrieval_literature_supports[6]] [30] [2_what_the_retrieval_literature_supports[6]] [30] [2_what_the_retrieval_literature_supports[7]] [24]
- **[S] TensorRT-LLM:** its n-gram example builds patterns from the prompt and generated tokens, documents Ampere-or-newer, BF16, paged KV and TP support, but is deprecated for removal in January 2027. Its example configuration is not a suitable drop-in prescription for a prefix-reuse-heavy deployment. [2_what_the_retrieval_literature_supports[8]] [23] [2_what_the_retrieval_literature_supports[8]] [23]
- **[S] llama.cpp:** `ngram-simple`, cache/map variants, and DFlash2-specific truncation provide useful behavioral references. A DSpark or other specialized head requires the matching checkpoint head; flags do not create those weights. [2_what_the_retrieval_literature_supports[9]] [7] [2_what_the_retrieval_literature_supports[9]] [7]
- **[I] SGLang:** adding a second speculative engine is unnecessary. Keep the existing DFlash2 verification and KV lifecycle, and change only how its proposal block is chosen.

## 3. A Small Fixed-8 Hybrid Worth Building

### Patch A: whole-block request-local routing

**[I] Proposed algorithm:**

1. Use token IDs already available for the current request's prompt and committed output. Earlier conversation turns are eligible insofar as they are present in that prompt. Do not introduce an output datastore shared with other requests.
2. Maintain a bounded suffix-to-continuation map. A small set of backoff lengths, such as 4, 8, 16 and 32 tokens, is a reasonable experimental starting point, not a published optimum.
3. Require seven available continuation tokens before bypassing DFlash2 generation. If fewer exist, use the baseline block rather than inventing padding or silently reducing width.
4. Gate on match length, continuation ambiguity, and recent request-local retrieval success. Hash collisions should be checked against token IDs for lookup fidelity.
5. Preserve the normal eight-row target verification and acceptance path.
6. Update the index only with authoritative prompt/committed tokens. Keep necessary draft-context maintenance even on cycles that bypass draft generation.

The first prototype should favor a simple bounded map over a full suffix tree or SAM. If lookup quality is promising but matching coverage is poor, a SAM becomes a justified second implementation rather than an up-front complexity cost.

**[I] Memory:** the upper-bound history implied by your supplied lengths is about 86,020 token positions per conversation. Even an extra dense int32 copy for 32 such histories is only about 10.5 MiB on GPU, although reusing existing history is preferable. Thirty-two seven-token int32 proposal blocks require just 896 bytes, before metadata. The index itself should initially live on CPU and have an explicit size cap; Python-container overhead must be measured rather than estimated from packed C++ suffix-tree figures.

**[I] TTFT:** do not retokenize, issue another target prefill, or synchronously build an elaborate index on the critical path. Build incrementally during existing prompt preparation, or leave retrieval disabled until the index is ready. Enforce the 2x TTFT limit independently for first and later turns.

### Patch B: selector-aware splice, not blind concatenation

**[S]** DFlash2 keeps top-16 candidates at each position, scores adjacent candidate pairs in parallel, and performs a final sequential walk through those precomputed scores. The inspected SGLang model exposes `CandidateSelector`, lattice building, and path sampling; its candidate tables are already part of the loaded model. [3_a_small_fixed_8_hybrid_worth_building[0]] [17] [3_a_small_fixed_8_hybrid_worth_building[1]] [46]

**[I] Conservative experiment:**

- Initially permit a retrieval override only when that token is already in the position's existing top-16 candidate set.
- Use a long, low-ambiguity source match and a calibrated selector margin as a gate.
- After choosing a different predecessor, re-walk the remaining path with the corresponding pairwise edges.
- Compare the resulting seven-token path with whole-block routing. Do not assume that mixing sources is better than choosing one.

Arbitrary retrieved IDs outside the lattice are still algorithmically safe if normally verified, but they do not automatically have existing unary scores or an entry in the precomputed candidate lattice. Supporting them is a different patch, not a free extension.

**Critical confidence trap:** in the inspected SGLang implementation, greedy rows replace `q_rows` with a one-hot distribution over the selected path. Its value of one is therefore not an acceptance-confidence estimate. Read the pre-one-hot scores if constructing a heuristic, and keep that decision on-device if possible rather than adding a per-cycle D2H synchronization. [3_a_small_fixed_8_hybrid_worth_building[1]] [46]

### What agreement can and cannot tell you

**[I]** Agreement among retrieval, the drafter's unary top choice, and the selector path is useful as a routing feature. It is not permission to accept a token without the target. Likewise, repeated identifier, file-path, tool-JSON, punctuation, or indentation patterns are hypotheses about this workload, not established first-failure categories in the cited Muse results.

A useful first version uses a few interpretable thresholds, not a new confidence model. Calibrate them against complete-cycle time and exact target-prefix matches, not draft loss or raw selector probability alone.

## 4. Rejected Tokens, Anchors, Confidence, And The Available Oracle Evidence

### What can be reused after rejection

**[I] Safe:** token IDs from eligible request-local spans can be realigned, reproposed, and verified again under the corrected prefix.

**[I] Not safe:** treating the rejected target suffix's KV as though it had been computed under the corrected prefix. A token match does not validate its old hidden state or continuation.

**[M] Token Recycling** demonstrates that rejected rows can contain useful candidate information. Updating from all draft rows rather than accepted rows alone increases reported mean accepted tokens from 1.63 to 2.69 on SpecBench and from 1.99 to 2.93 on MBPP. But this uses target top-k candidate adjacency and a much larger tree budget. [4_rejected_tokens_anchors_confidence_and_the_available_oracle_evidence[0]] [12] [4_rejected_tokens_anchors_confidence_and_the_available_oracle_evidence[0]] [12]

**[I] Your source restriction is stricter:** if draft tokens must literally come from the request's conversation text, unchosen target top-k candidates are not automatically eligible source tokens. Start with observed spans. Also, top-k extraction is not free when the healthy greedy path needs only argmax.

### Why ReAnchor and Carryover do not directly qualify

| Method | Reported benefit | Mechanism | Decision for your deployment |
|---|---|---|---|
| **ReAnchor** | **[M]** On H100, batch one, four target models and eight benchmarks: average acceptance +15.2% and decoding speed +13.4% at T=0; +11.8% and +6.9% at T=1. | Training-free shifted anchors from discarded verifier states; additional independent draft blocks, token-match attachments, and joint trie verification. | **Not directly eligible.** Extra blocks/trie verification violate the fixed-8/no-tree constraint. No cited flat-eight-row ablation establishes the benefit you would retain. |
| **Carryover** | **[M]** Example Qwen3-4B result: acceptance 3.78 to 4.14 and speedup 3.34x to 3.60x at T=0. | Rejected hidden states become temporary drafter context, with inference-aligned draft-verify-draft training. | **Excluded by no training/new weights.** The reported method trains three additional epochs after its baseline checkpoint. |
| **ReSpec** | **[M]** Vicuna-7B reports 3.05x and 133.10 tokens/s on an A100-based setup. | Entropy-triggered retrieval, feedback-based selection, and source-aware relaxed verification. | **Exclude the reported acceleration as evidence for exact greedy use.** Borrow only routing ideas, retaining strict verification. |

Sources: ReAnchor [4_rejected_tokens_anchors_confidence_and_the_available_oracle_evidence[1]] [20] [4_rejected_tokens_anchors_confidence_and_the_available_oracle_evidence[1]] [20] [4_rejected_tokens_anchors_confidence_and_the_available_oracle_evidence[1]] [20]; Carryover [4_rejected_tokens_anchors_confidence_and_the_available_oracle_evidence[2]] [19] [4_rejected_tokens_anchors_confidence_and_the_available_oracle_evidence[2]] [19]; ReSpec [4_rejected_tokens_anchors_confidence_and_the_available_oracle_evidence[3]] [18] [4_rejected_tokens_anchors_confidence_and_the_available_oracle_evidence[3]] [18] [4_rejected_tokens_anchors_confidence_and_the_available_oracle_evidence[3]] [18].

### The strongest published selection oracle is not a Muse oracle

**[M]** DFlash2's author reports this conditional recall experiment for a five-layer Qwen3-4B drafter on GSM8K. Hardware is not specified for this particular table:

| Draft position | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recall@1 | 85.4% | 80.3% | 79.4% | 78.3% | 77.5% | 75.9% | 72.9% |
| Recall@16 | 99.5% | 97.3% | 94.8% | 92.6% | 90.8% | 89.4% | 87.8% |

The reported acceptance length is 4.27 for top-one selection versus 6.79 for an oracle choosing the correct top-16 candidate. The actual selector raises 4.27 to 4.61, with a reported 0.6% drafting-latency increase and 2.0M added parameters. Your baseline already has DFlash2's selector, so that 4.27-to-4.61 improvement is not available again. [4_rejected_tokens_anchors_confidence_and_the_available_oracle_evidence[4]] [17] [4_rejected_tokens_anchors_confidence_and_the_available_oracle_evidence[4]] [17]

**[I] What is missing:** no cited source provides your workload's complete accepted-length distribution, first-failure token taxonomy, or a request-local retrieval oracle against Muse DFlash2 at fixed width eight.

For seven proposals:

`E[C] = 1 + sum over i=1..7 of P(the first i proposals all match the target)`

A mean near four does not identify that survival curve. Instrument:

- Histogram of `m = 0..7`, including full acceptance.
- Prefix-survival probability and failure hazard by position.
- First-failure token class, using a proposed taxonomy such as identifiers, paths, numbers, whitespace, JSON syntax, and end markers.
- Lookup coverage, ambiguity, source distance, and measured lookup time.
- Draft-generation, verification, acceptance/KV, and host time separately.
- Expert-union size or an available routing-work proxy.

**[I] Counterfactual caution:** baseline verification logits are valid for evaluating another draft only while its prefix agrees with the inputs actually verified. Do not count later token matches under a wrong prefix as an oracle accepted continuation. Longer counterfactuals need proper verified replay.

## 5. Verification, Bonus Tokens, And KV: Optimize Only The Work That Is Still There

### Preserve the actual commit contract

**[S]** SGLang's DFlash worker constructs position zero from the current anchor, verifies the block, and commits matched proposals plus a correction/bonus token. TensorRT-LLM similarly budgets `1 + max_draft_len` target inputs; vLLM's rejection sampler follows first-mismatch correction and bonus semantics. [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[0]] [45] [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[0]] [45] [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[1]] [37] [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[2]] [36]

**[I] Important KV distinction:** the current anchor and matched proposal inputs have valid target KV. The newly predicted correction/bonus is emitted but is processed as an input in the next cycle. Do not infer that every newly emitted token already has valid target KV.

The inspected SGLang worker has explicit committed-hidden-state append and compact-draft-cache rebuilding paths. Reuse their lifecycle rather than adding a parallel cache-commit implementation. [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[0]] [45] [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[0]] [45]

### Greedy verification already avoids a large unnecessary gather

**[S]** The pinned v0.5.23 worker's `_can_skip_verify_logits` accounts for selector sampling, grammar, logprobs, and sampling adjustments. Its eligible greedy path uses deferred argmax. The mere presence of a DFlash2 selector does not imply that greedy verification must gather full logits: selector sampling is activated for the relevant non-greedy case. [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[3]] [51] [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[3]] [51] [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[3]] [51] [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[3]] [51]

**[I] Action:** record the actual branch taken for your requests. If a grammar or penalty intentionally requires another path, removing it would change the problem, not optimize it.

A later sparse-verification PR reinforces the distinction: it says greedy batches already use deferred argmax. Its reported sampled top-k optimization requires environment-variable opt-in and is not your eligible greedy/no-env-change path. On four GB300s it reports sampled throughput gains of 4.6% at concurrency one, 0.4% at eight, 1.3% at 32, and 3.2% at 64. Those are not applicable forecasts. [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[4]] [49] [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[4]] [49]

### Why most early-skip proposals fail

**[I]** With ordinary full target verification, the first mismatch becomes known after the final target prediction. Thus:

- Exiting the acceptance scan early saves only acceptance bookkeeping.
- Masking unused rows after executing the same eight-row kernels does not save the target's expert-layer work.
- Splitting verification into, for example, four rows and then four more repeats launches, weight streaming, and collectives. It needs direct evidence before consideration on this large MoE.
- Generating eight rows but verifying a shorter real prefix can save work only if runtime widths and graph/kernel paths actually avoid that work.

**[S]** llama.cpp's DFlash2 implementation provides a concrete truncation control: stop the draft at the first selector probability below `--spec-draft-p-min`. But SGLang has had a verification-width bug where using proposal count rather than actual runtime width omitted the bonus token or produced wrong SWA offsets. Any width patch must cover eager execution, graph capture, padded replay, and sliding-window positions. [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[5]] [7] [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[6]] [2]

### What to borrow from the megakernel implementation

**[M]** `sgl-muse-mega` reports up to 1,109 tokens/s and 2.1x SGLang at the same acceptance on eight GB300s, batch-one greedy GSM8K, using a DFlash2 token tree. Its kernels target SM103a and a CUDA 13.1 GB300 stack. That is neither a small Hopper patch nor an apples-to-apples fixed-eight-row result. [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[7]] [3] [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[8]] [22]

**[S]** Its `verify_accept.cu` fuses LM-head computation, argmax, and acceptance without materializing a full logits row, exchanging tagged best-value/token words. This is useful code-reading material for the commit protocol. It is not a new full-logit-gather saving if your SGLang fast path is already active. [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[9]] [26] [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[9]] [26] [5_verification_bonus_tokens_and_kv_optimize_only_the_work_that_is_still_there[8]] [22]

**[I] Exactness warning:** preserve the baseline's rounding/casting, tie, and NaN behavior. An unrounded FP32 argmax need not equal argmax after the baseline's lower-precision output cast on near-ties. Do not port the head's numerical contract merely because both implementations are called greedy.

## 6. Raw Measurements That Are Relevant, With Their Limits

### Model-specific acceptance measurements

| Source/setup | Reported acceptance length | What it tells you |
|---|---|---|
| **[M] RadixArk Muse-Spark DFlash2:** two independent ARM64 GB300 replicas, each TP4/EP4; FP8 target KV, BF16 draft KV | GSM8K **5.370116**; AIME26 **4.194966**; GPQA Diamond **3.879590**; MindCube **3.253494**; VideoMME short **3.743335** | Muse acceptance varies substantially by task. Different hardware, TP, KV precision, and workload from yours. |
| **[M] NVIDIA Muse-Spark DFlash2 card:** GB300/vLLM evaluation, draft length seven | MT-Bench greedy **4.01** versus sampled **3.66**; SPEED qualitative **4.08/3.68**; SPEED throughput with 32k inputs **3.59/3.26** | A mean near four is plausible; it does not reveal the survival distribution or retrieval headroom. |
| **[M] DFlash2 author comparisons** | Qwen3.8-27B, block eight: DFlash2 **4.80**, MTP **4.28**, DSpark **3.62**. Muse Glimmer, block 16: DFlash2 **5.70**, DFlash **4.44**, DSpark **4.48** | Different targets and block sizes; not evidence that swapping heads helps your existing Muse DFlash2. |

Sources: [6_raw_measurements_that_are_relevant_with_their_limits[0]] [48] [6_raw_measurements_that_are_relevant_with_their_limits[1]] [47] [6_raw_measurements_that_are_relevant_with_their_limits[1]] [47] [6_raw_measurements_that_are_relevant_with_their_limits[2]] [17].

### Retrieval and code-generation measurements

| Method/setup | Raw reported result | Portability limit |
|---|---|---|
| **[M] SuffixDecoding, one H100, Llama-3.1-8B, batch one** | SWE-Bench: linear suffix **7.821** mean tokens/step and **2.452x**; prompt lookup **3.168** and **1.495x**; Token Recycling **3.054** and **1.358x**. | Different target, source regime, and draft budget. EAGLE-2/3 had sequence-length limitations in this SWE setup. |
| **[M] REST, RTX A6000, batch one** | Greedy HumanEval: CodeLlama-7B **2.36x**, 13B **2.27x**. Greedy MT-Bench: Vicuna-7B **1.69x**, 13B **1.77x**. Retrieval including trie construction reported below **1 ms/generated token**. | External code/chat datastores and tree verification; no current-conversation personalization guarantee. |
| **[M] ANPD, RTX 3090 setups** | LLaMA-7B: CNN/DM **2.7455x**, XSum **3.1195x**. LLaMA-2-13B: **2.9088x/2.6063x**. CodeLlama-13B HumanEval **3.6665x**. | Seven-billion models used one 3090; 13B used four. AR baselines, not DFlash2; unrelated serving stack. |
| **[M] Token Recycling, A100-80GB, greedy batch one, PyTorch 2.3/CUDA 12.2** | Vicuna-7B SpecBench: AR **54.30**, TR **110.06 tokens/s**, **2.03x**. CodeLlama-7B MBPP: **56.15 to 131.20**, **2.34x**. At 13B/33B, SpecBench **1.89x/1.91x**; MBPP **2.26x/2.34x**. | Approximately 80-node tree, not seven proposals. The **1.95 MB** adjacency result depends on the tested vocabulary and `k=8`. |

Sources: [6_raw_measurements_that_are_relevant_with_their_limits[3]] [9] [6_raw_measurements_that_are_relevant_with_their_limits[3]] [9]; REST [6_raw_measurements_that_are_relevant_with_their_limits[4]] [15] [6_raw_measurements_that_are_relevant_with_their_limits[4]] [15]; ANPD [6_raw_measurements_that_are_relevant_with_their_limits[5]] [16] [6_raw_measurements_that_are_relevant_with_their_limits[5]] [16] [6_raw_measurements_that_are_relevant_with_their_limits[5]] [16] [6_raw_measurements_that_are_relevant_with_their_limits[5]] [16]; TR [6_raw_measurements_that_are_relevant_with_their_limits[6]] [12] [6_raw_measurements_that_are_relevant_with_their_limits[6]] [12].

**[S] Revision caution:** Token Recycling's repository reports a separate 107.52 tokens/s, 2.09x comparison, while the paper table above reports 110.06 and 2.03x. Do not mix the two baselines. A dense per-request adjacency table costs `vocabulary_size * k * sizeof(token_id)`, not universally less than 2 MB. [6_raw_measurements_that_are_relevant_with_their_limits[7]] [6] [6_raw_measurements_that_are_relevant_with_their_limits[6]] [12]

### Lookup and host-overhead measurements

| Component/setup | Raw measurement | Meaning for your patch |
|---|---|---|
| **[M] Optimized production SuffixDecoding, vLLM** | End-to-end speedups **1.96-3.12x** on BlazeEdit and **1.0-1.28x** on SpecBench. Custom maps up to **3.4x** faster and **2.3x** lower memory; top-child selection **2.2x** faster. | CPU data structures matter. These are not fixed-eight Muse results. Earlier CPU overhead degraded high-concurrency performance. |
| **[M] vLLM n-gram scan PR, RTX PRO 6000 Blackwell Server, batch 64, history 32,768, lookup 1:16** | Periodic history **61.282 to 24.193 us**; random **60.386 to 23.905 us**, about **2.53x** operator speedup. | Shared suffix comparisons are a useful kernel idea. The source explicitly says these are operator timings, not serving gains. |
| **[M] vLLM host-bookkeeping PR, MI355X/ROCm** | At 509 requests: microbenchmark about **522 to 127.12 us**; one in-engine comparison **478.0 to 142.6 us** per step. | Avoid per-request host overhead. The author corrected the explanation: `.item()` read a pinned host buffer, not a device sync. The PR was closed after the V2 path superseded it. |

Sources: [6_raw_measurements_that_are_relevant_with_their_limits[8]] [1] [6_raw_measurements_that_are_relevant_with_their_limits[8]] [1]; [6_raw_measurements_that_are_relevant_with_their_limits[9]] [44] [6_raw_measurements_that_are_relevant_with_their_limits[9]] [44]; [6_raw_measurements_that_are_relevant_with_their_limits[10]] [31] [6_raw_measurements_that_are_relevant_with_their_limits[10]] [31].

**[I] H100 microbenchmark implication:** you can validate lookup cost, graph-safe path selection, and buffer behavior locally. You cannot derive eight-H200 NVSwitch end-to-end gain from a Blackwell scan speedup or a ROCm host-loop result.

## 7. Negative Results, Correctness Risks, And Unverified Areas

These are reports on their stated versions and hardware, not claims that your pinned deployment has the same defect.

| Report | Evidence | Required protection |
|---|---|---|
| **Runtime verification width / bonus / SWA offsets** | **[S]** SGLang PR #39859 corrects draft-count versus runtime-width handling and adds eager/capture/padded/SWA regression coverage. Full model-server and ROCm tests were not run in that report. | Test every supported width and graph path; never infer width from proposal count alone. |
| **Greedy divergence with thinking enabled** | **[M]** Issue #38009 reports deterministic divergence at completion token 30 on Qwen3.8-27B/DFlash2, BF16 TP4, four RTX 3090s in a development image; non-thinking matched for 64 tokens. | Compare complete token sequences with target-only, including reasoning-enabled paths. Algorithmic losslessness does not prove implementation parity. |
| **DFlash block-layout mismatch** | **[M/S]** Issue #40144 describes differing anchor-first conventions and severe acceptance loss on an A800 Qwen experiment. | Validate the installed checkpoint's layout; do not blindly drop hidden-state position zero or change block conventions. |
| **Prefix-cache reuse lost with a draft** | **[M]** vLLM issue #54094 reports a byte-identical 1,040,011-token prompt obtaining a 1,038,240-token target-only hit but zero reuse with DFlash2; draft SWA grouping needed separate attention after a partial fix. | Check your already-implemented prefix reuse after every patch, especially later turns. This is not a recommendation to add another cache. |
| **Sporadic illegal memory access** | **[M]** An older SGLang 0.5.6.post2/RTX A6000 DFlash report survived dozens of requests before failing; an OOB-gather patch did not fully eliminate it. | Stress prefill-to-decode transitions, request removal, and accepted-length edge cases. An asynchronous failure may surface at an unrelated `.item()`. |
| **PD state/hand-off crash or hang** | **[M]** A Kimi-K3/DFlash report on older SGLang describes missing speculative state at decode-side startup; subsequent patched tests report successful request sets. | Relevant as a lifecycle warning, not evidence against your non-PD configuration. Do not create a second unsynchronized draft-state lifecycle. |

Sources: [7_negative_results_correctness_risks_and_unverified_areas[0]] [2]; [7_negative_results_correctness_risks_and_unverified_areas[1]] [34] [7_negative_results_correctness_risks_and_unverified_areas[1]] [34]; [7_negative_results_correctness_risks_and_unverified_areas[2]] [32]; [7_negative_results_correctness_risks_and_unverified_areas[3]] [29] [7_negative_results_correctness_risks_and_unverified_areas[3]] [29] [7_negative_results_correctness_risks_and_unverified_areas[3]] [29]; [7_negative_results_correctness_risks_and_unverified_areas[4]] [42]; [7_negative_results_correctness_risks_and_unverified_areas[5]] [41] [7_negative_results_correctness_risks_and_unverified_areas[5]] [41].

### Chinese-language engineering evidence

- **[S] SAM's author explanation on Zhihu** explicitly contrasts brute-force prompt lookup, REST's suffix-array retrieval, and SAM's longest-suffix matching, and describes static/dynamic automatons and match-length-based combination. It links the primary paper and implementation. Its stated PLD summarization result is 2.44x, without enough hardware context to use as a forecast. [7_negative_results_correctness_risks_and_unverified_areas[6]] [39] [7_negative_results_correctness_risks_and_unverified_areas[6]] [39]
- **[M] An independent Chinese-language reproduction report** on AMD consumer hardware did not reproduce an advertised DFlash2 speed claim. Its Qwen3.8-27B GGUF runs were around 26.9-33.1 tokens/s across configurations, and it discusses flags/artifact compatibility and silent AR fallback. This is useful negative integration evidence, not a Hopper performance comparison. See the linked report in References.

### Explicitly unverified

**[I] No direct measurement was found for** request-local retrieval plus Muse DFlash2, exactly eight verification rows, on eight H200s with your agentic trace and concurrency levels. Nor was there a published first-failure taxonomy or full acceptance histogram for that configuration.

**[S] Version boundary:** the worker's greedy-fast-path assessment is pinned to v0.5.23. Several useful model/lattice/KV implementation references are from `main`; their symbol names and behavior must be checked against the installed package before patching.

**[I] Artifact limitation:** the TensorRT-LLM speculative-model implementation path examined during research was not successfully retrieved in full. Its PR descriptions and the accessible DFlash worker are useful references, but not proof of end-to-end parity with your installed stack.

## 8. Synthesis: The Smallest Experiment With A Credible Payoff

### Implement these two patches, in order

**1. Instrumentation plus conservative lookup routing.**

**[I]** Keep target math, KV layout, eight-row verification, and acceptance unchanged. Add a bounded request-local lookup and record complete-cycle timing. Initially run lookup in shadow mode, recognizing the counterfactual-prefix limitation above. Then enable whole-step routing only for full-length, unambiguous continuations.

**2. Selector-aware splice only if lookup shows real coverage.**

**[I]** Reuse existing top-16 candidates and pairwise scores. Re-walk the tail after an override. If this needs a large replacement sampler or exceeds the approximately 10 KB comfortable patch budget, stop and retain the simpler routing experiment.

Do not begin with a full SAM port, Token Recycling's tree, ReAnchor's trie, a new DSpark confidence head, another attention kernel, or a megakernel rewrite.

### Three real-node comparisons

| Run | Change | Decision data |
|---|---|---|
| **Baseline** | Instrument unmodified DFlash2; shadow lookup only | `m` histogram; complete cycle breakdown; lookup coverage; exact greedy parity; later-turn prefix hits; TTFT and logical tokens/s/GPU at 1, 4, 16, 32 concurrency. |
| **Routing** | Enable conservative full-block lookup routing | Net `C/T`, draft-generation work actually avoided, expert-routing changes, and whole-workload gain including first prefill. |
| **Splice** | Enable selector-aware splice, or shorter-width verification only if width is negotiable | Compare against routing and baseline, not just a weaker lookup variant; retain only if complete workload improves. |

**[I] Local H100 work before those runs:** test all accepted lengths, first-token mismatch, full acceptance and bonus, ties, stop/EOS behavior, request filtering, graph replay, SWA boundaries, and source isolation. Use synthetic logits and token histories to validate mechanics without requiring the full target.

**[I] Benchmark discipline:** preserve the prescribed within-conversation prefix reuse and compare equivalent fresh-session/cache states between arms. Include all 13 turns and the first prefill. Do not report decode-only improvement as logical total-throughput improvement. Measure TTFT separately rather than assuming a throughput win satisfies its bound.

### Bottom line

**[I] The defensible recommendation is an experiment, not a promised multiplier.** A request-local seven-token lookup with whole-step routing is the best fit to your constraints; selector-aware splicing is the next plausible refinement. Both retain strict target verification and require no new weights or precompiled-extension rebuild.

If you move from four to five committed tokens with approximately unchanged complete-cycle time, the illustrative whole-workload gain is only about **4.5% at concurrency 32**, but **8.5-12.1% at concurrency 1-4** under your supplied decode shares. That is worth testing with a small patch. It does not justify importing the literature's 2-5x AR-baseline headlines, and it does not remove the need to address the first-prefill-dominated 32-way workload elsewhere.

## References And Concrete Code Paths

### Primary papers and method implementations

1. **SuffixDecoding**: paper, ArcticInference, production optimization article.
2. **SAM-Decoding**: ACL paper, repository and usage. Entry points: `samd/inference/cli.py`, `samd_sam_only/inference/cli.py`; request-only experiments can disable the static SAM with the documented `--sam_path None` configuration.
3. **Token Recycling**: ACL paper, repository.
4. **REST**: paper, repository.
5. **ANPD**: paper, repository.
6. **DFlash/DFlash2**: DFlash paper, repository, DFlash2 author article.
7. **Rejected-state extensions**: ReAnchor, Carryover, ReSpec, DSpark paper.

### Model cards and patch locations

8. **Muse acceptance/configuration**: RadixArk model card, NVIDIA model card.
9. **Pinned SGLang worker**: `v0.5.23/.../speculative/dflash_worker_v2.py`. Inspect `_can_skip_verify_logits`, `_accept_block`, sampling-parameter staging, block assembly, and the target verification call.
10. **SGLang main references, not pinned guarantees**: `models/dflash.py`, `speculative/dflash_worker_v2.py`, `speculative/dflash_info_v2.py`. Relevant symbols: `CandidateSelector`, `build_lattice`, `sample_path`, `_selector_lattice`, `_DflashDraftSampler`, committed-hidden append, and compact-cache rebuild.
11. **vLLM references**: suffix developer docs, `suffix_decoding.py`, `ngram_proposer_gpu.py`, `rejection_sampler.py`, scan PR #67628, host-overhead PR #58356.
12. **Other engines**: llama.cpp speculative documentation, TensorRT-LLM n-gram example, TensorRT-LLM DFlash worker, DFlash2 support PR.
13. **Megakernel reference**: repository, kernel map, `dflash/verify_accept.cu`.

### Negative reports and Chinese-language sources

14. SGLang: runtime-width PR #39859, greedy divergence #38009, layout mismatch #40144, illegal access #20884, PD lifecycle #36140, sampled sparse verification #50244.
15. vLLM: prefix-reuse report #54094.
16. Chinese-language sources: SAM author explanation, independent DFlash2 reproduction report.

## References

1. *SuffixDecoding at Production Scale with Arctic Inference and vLLM*. https://www.snowflake.com/en/engineering-blog/suffixdecoding-arctic-inference-vllm
2. *Use runtime token widths for Triton speculative verification by merrymercy · Pull Request #39859 · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/pull/39859
3. *GitHub - facebookresearch/sgl-muse-mega: Ultrafast low latency megakernel for Muse Spark Open - 1000+ tok/s · GitHub*. https://github.com/facebookresearch/sgl-muse-mega
4. *DFlash: Block Diffusion for Flash Speculative Decoding*. https://proceedings.mlr.press/v306/chen26bv.html
5. *Speculative decoding - Meta Model API*. https://ai.developer.meta.com/docs/muse-glimmer/spec-decode
6. [GitHub - Luowaterbi/TokenRecycling: [ACL2025 Oral🔥]Turning Trash into Treasure: Accelerating Inference of Large Language Models with Token Recycling · GitHub](https://github.com/Luowaterbi/TokenRecycling)
7. *llama.cpp/docs/speculative.md at master · ggml-org/llama.cpp · GitHub*. https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
8. *SAM Decoding: Speculative Decoding via Suffix Automaton*. https://aclanthology.org/2025.acl-long.595.pdf
9. *SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications*. https://arxiv.org/html/2411.04975v2
10. *SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications | NeurIPS 2025 Spotlight*. https://suffix-decoding.github.io/
11. *LFM2.5-DSpark: Up to 3.2x Faster Inference from H100 to MacBook | Blog | Liquid AI*. https://www.liquid.ai/blog/lfm2.5-dspark
12. *Turning Trash into Treasure: Accelerating Inference of Large Language Models with Token Recycling*. https://aclanthology.org/2025.acl-long.338.pdf
13. *DSpark Speculative Decoding (Draft Training) Design — Megatron Bridge*. https://docs.nvidia.com/nemo/megatron-bridge/nightly/training/dspark-speculative-decoding.html
14. [[TRTLLM-15788][feat] Add dflash 2 support by mikeiovine · Pull Request #18155 · NVIDIA/TensorRT-LLM · GitHub](https://github.com/NVIDIA/TensorRT-LLM/pull/18155)
15. *REST: Retrieval-Based Speculative Decoding*. https://arxiv.org/html/2311.08252
16. *Lossless Acceleration of Large Language Model via Adaptive N-gram Parallel Decoding*. https://arxiv.org/html/2404.08698v2
17. *DFlash 2: Keep Drafting Parallel — Inco AI*. https://inco.ai/blog/dflash2
18. *When, What, and How: Rethinking Retrieval-Enhanced Speculative Decoding*. https://arxiv.org/html/2511.01282
19. *Carryover Drafting: Recycling Rejected States for Speculative Decoding*. https://arxiv.org/html/2609.14717v1
20. *ReAnchor: Reusing Rejected Verifier States for Diffusion Drafting*. https://arxiv.org/html/2610.26531v1
21. *Sgl Muse Mega*. https://api.github.com/repos/facebookresearch/sgl-muse-mega/git/trees/main?recursive=1
22. *sgl-muse-mega/sgl_muse_mega/muse_spark/sm103/kernels/README.md at main · facebookresearch/sgl-muse-mega · GitHub*. https://github.com/facebookresearch/sgl-muse-mega/blob/main/sgl_muse_mega/muse_spark/sm103/kernels/README.md
23. *TensorRT-LLM/examples/ngram/README.md at main · NVIDIA/TensorRT-LLM · GitHub*. https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/ngram/README.md
24. *vllm/vllm/v1/spec_decode/suffix_decoding.py at main · vllm-project/vllm · GitHub*. https://github.com/vllm-project/vllm/blob/main/vllm/v1/spec_decode/suffix_decoding.py
25. *vllm/vllm/v1/spec_decode/ngram_proposer_gpu.py at main · vllm-project/vllm · GitHub*. https://github.com/vllm-project/vllm/blob/main/vllm/v1/spec_decode/ngram_proposer_gpu.py
26. *sgl-muse-mega/sgl_muse_mega/muse_spark/sm103/kernels/dflash/verify_accept.cu at main · facebookresearch/sgl-muse-mega · GitHub*. https://github.com/facebookresearch/sgl-muse-mega/blob/main/sgl_muse_mega/muse_spark/sm103/kernels/dflash/verify_accept.cu
27. *GitHub - snowflakedb/ArcticInference: ArcticInference: vLLM plugin for high-throughput, low-latency inference · GitHub*. https://github.com/snowflakedb/ArcticInference
28. *GitHub - z-lab/dflash: DFlash: Block Diffusion for Flash Speculative Decoding · GitHub*. https://github.com/z-lab/dflash
29. [[Bug]: DFlash2 + YaRN identical 1.04M prompt gets zero prefix-cache reuse while target-only reuses ~1.039M tokens · Issue #54094 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/issues/54094)
30. *Suffix Decoding ¶*. https://docs.vllm.ai/en/latest/features/speculative_decoding/suffix
31. [[Perf][Spec Decode] Drop the per-request .item() from the ngram_gpu draft-trim loop by ZhengGong-amd · Pull Request #58356 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/58356)
32. [[Bug] DFLASH draft layout is assumed, not validated: anchor-first checkpoints shift every position silently · Issue #40144 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/issues/40144)
33. *SAM-Decoding/README.md at main · hyx1999/SAM-Decoding · GitHub*. https://github.com/hyx1999/SAM-Decoding/blob/main/README.md
34. [[Bug] [DFlash2] Greedy output diverges from target-only Qwen3.8-27B when thinking is enabled · Issue #38009 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/issues/38009)
35. *DFlash: Block Diffusion for Flash Speculative Decoding*. https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26bv/chen26bv.pdf
36. *vllm/vllm/v1/sample/rejection_sampler.py at main · vllm-project/vllm · GitHub*. https://github.com/vllm-project/vllm/blob/main/vllm/v1/sample/rejection_sampler.py
37. *TensorRT-LLM/tensorrt_llm/_torch/speculative/dflash.py at main · NVIDIA/TensorRT-LLM · GitHub*. https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/speculative/dflash.py
38. *Dflash Utils*. https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/speculative/dflash_utils.py
39. *SAM-Decoding 基于后缀自动机的投机解码算法 类OpenAI Predicted Outputs功能的开源实现 - 知乎*. https://zhuanlan.zhihu.com/p/5841399739
40. *227 tok/s 的投机解码宣称：一次完整的复现失败 · @sincoice 的博客*. https://blog.i8i8.xyz/posts/speculative-decoding-claim-unreproduced
41. [[Bug] DFLASH speculative decoding is not supported under PD disaggregation: spec_info None crash, then watchdog self-kill · Issue #36140 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/issues/36140)
42. [[DFlash] Sporadic CUDA illegal memory access in dflash_worker_v2.py:335 · Issue #20884 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/issues/20884)
43. *sglang/python/sglang/srt/speculative/dflash_info_v2.py at main · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/dflash_info_v2.py
44. [[Perf][Spec Decode] Reuse suffix comparisons in GPU n-gram lookup by WhiteNight123 · Pull Request #67628 · vllm-project/vllm · GitHub](https://github.com/vllm-project/vllm/pull/67628)
45. *sglang/python/sglang/srt/speculative/dflash_worker_v2.py at main · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/dflash_worker_v2.py
46. *sglang/python/sglang/srt/models/dflash.py at main · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/dflash.py
47. *nvidia/Muse-Spark-Open-816B-A42B-DFlash2 · Hugging Face*. https://huggingface.co/nvidia/Muse-Spark-Open-816B-A42B-DFlash2
48. *RadixArk/Muse-Spark-Open-DFlash2 · Hugging Face*. https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2
49. [[Perf] DFLASH: Verify top-k sampled batches on the all-gathered top-k support (opt-in) by shyeh25 · Pull Request #50244 · sgl-project/sglang · GitHub](https://github.com/sgl-project/sglang/pull/50244)
50. *Release v0.5.23 · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/releases/tag/v0.5.23?plain=1
51. *sglang/python/sglang/srt/speculative/dflash_worker_v2.py at v0.5.23 · sgl-project/sglang · GitHub*. https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/speculative/dflash_worker_v2.py
