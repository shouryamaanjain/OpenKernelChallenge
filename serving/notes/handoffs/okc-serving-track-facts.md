---
name: okc-serving-track-facts
description: "OKC serving track - dates, quotas, scoring, validation, judge config and the Nov 11 rule changes (lossless, editable flags, +2 GB), as re-read on 2026-11-11"
metadata:
  node_type: memory
  type: project
  originSessionId: b4eabac4-3a0e-4bb8-aefa-10559eea4986
  modified: 2026-11-11T18:59:44.531Z
---

Serving track of openkernelchallenge.dev (the only track with prizes: $100k, 1st $50k ... 6th-10th $1k).

- **Window:** opens 2026-11-12 09:00 PT (17:00 UTC), closes 2026-11-19 23:59 PT (2026-11-20 08:00 UTC). Postponed twice already; re-check the updates feed. Submissions get HTTP 409 while closed.
- **Quota:** 1 scored run + 3 check runs per day, reset 00:00 UTC. So ~8 scored + ~24 check runs in the whole track.
- **Kernel track result:** we finished #76 overall (decode_layer #72, moe #56, attention #35, bf16_proj #49).
- **Scored run:** whole 8xH200 node, up to 90 min. Ladder: concurrency 1, 4, 16 (3 reps, 2 conversations per slot) and 32 (1 rep, 1 conversation per slot). Check run: 40 min deadline, unscored; default rung is concurrency 16 x 1 rep, and `/api/v1/serving` `check.users` / `rungs_by_users` suggests the load level (1/4/16/32) can be chosen (CLI 0.7.2 has no option for it yet); `rescore_conversations: 10`.
- **Score:** throughput (tok/s per GPU) read off our throughput-vs-interactivity curve at stock SGLang's interactivity (tok/s per user), vs stock on the same node, averaged over loads. Exact interpolation formula is NOT published.
- **Gates:** every request returns exactly 220 tokens; outputs compared with stock token by token and must agree "nearly as well as stock agrees with itself"; TTFT <= 2x stock at each load; at most +2 GB GPU memory per GPU over stock. Result fields seen in the CLI binary: first_agreement, later_agreement, agreement_min, prefill_kl_mean, matching prefix, short_outputs, ttft_first_p*, ttft_p*, tok_s_per_gpu, tok_s_per_user_p*, per_rung, frontier, vs_stock, log_tail.
- **Rule changes of 2026-11-11:** (1) patches must be LOSSLESS - "no lower precision, approximations or skipped work beyond what stock SGLang does" (the kernel track's allowances for approximate math / FP8 P / FP16 accumulation no longer apply); (2) launch flags may be added/changed/dropped except a denied list (precision, model, context length, external state, and judge-set ones incl. --max-running-requests, --cuda-graph-max-bs-decode, --speculative-draft-model-path) - via `"flags": {...}` in `POST /serving/submissions`, or a `flags` file that `okc serve init` is supposed to write (CLI 0.7.2 does not write it yet); (3) base is SGLang v0.5.23 = commit 297e54fd, image `lmsysorg/sglang:v0.5.23` (same digest f832b5c3 as local `okc-serving:judge`).
- **Clarified by okc 0.8.2 (released 2026-11-12; `okc serve init` now writes the current RULES.md and a `flags` file - copies are in `/home/ubuntu/okc-work/serving/`):** conversations are sampled greedily (temperature 0). Score = at each load, our throughput (tok/s per GPU) at stock's per-user speed on the same node divided by stock's; the final score is the GEOMETRIC MEAN over the four loads (stock = 1.00), so a loss at one load costs multiplicatively. Check runs take ~25 min and can pick the load: `okc serve check patch.diff [--users 1|4|16|32] [--flag name=value ...]`; `okc serve submit patch.diff [--flag ...]`. A refused patch/flag (422) does not use a run; a run whose server crashes does, including on a flag SGLang does not know. Memory rule: at most 2 GB more GPU memory per GPU than stock at peak; raising `--mem-fraction-static` counts (each 0.01 is about 1.4 GB). The fixed-flag list in `flags` does NOT include `--speculative-num-draft-tokens`, `--prefill-decode-interval`, `--swa-full-tokens-ratio`, `--page-size`, `--chunked-prefill-size`; it does include `--speculative-draft-kv-cache-dtype`, `--kt-*`, `--speculative-ngram-external-corpus-path`.
- **Final standing:** top entries rerun several times, also on held-out conversations; SGLang maintainers review finalists' patches and mergeability is a factor in choosing winners. Leaderboard private until the track ends.
- **Patch:** git diff vs 297e54fd, only under python/sglang/ (not srt/model_loader/), source + JSON only, <= 400 KB, no added line > 400 chars, readable source. Forbidden words (2026-11-11 list): KC_RESULT, KC_SERVING, /kc-root, result_secret, serviceaccount.
- **Spirit rules:** no special-casing the workload or its load levels, must not break other models/GPUs, reviewable like a real SGLang PR (the repo's own `.claude/rules/*.md` and `.claude/skills/` state the house style - follow them); drafter stays DFlash with released weights; extra drafting only from the request itself (prompt lookup / n-grams).
- **Board keeps a team's BEST run (verified 2026-11-17 in `https://openkernelchallenge.dev/llms.txt`, API list):** `POST /jobs/{job_id}/withdraw` / `okc withdraw <job>` "take one of your runs off its board for good; your next-best run takes its row". The Nov 17 run e9e77289 (2.607) read +13.5 GB of memory, over the +2 GB rule.

**Why:** these numbers drive what kind of patch is worth writing.
**How to apply:** validate locally and with check runs first. See [[okc-serving-sources]] for where to re-verify, [[okc-serving-local-env]] for what can run locally, [[okc-serving-model-facts]] for the model/workload shape.
