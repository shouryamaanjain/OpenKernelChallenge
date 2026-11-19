# b121: row-independence test design (rows 1-7 of the verify block, bit for bit) - design only, not run

## What L1d does and does not prove

The step (`research/b119/steps.sh:8, 26-29`, `research/b119/pair_lookup.sh:27-46`) is set up as follows:
- d = the candidate tree, `SGLANG_OPT_DFLASH_LOOKUP=0`, with the unseeded dummy drafter. a uses the RIG_SEED_DRAFT one.
- Both run on the 6-layer real-like model at TP4, with lending, pull and one replica row.
- The comparison is with a = snap-PL9q12, on greedy `ignore_eos` calls with top-2 logprobs.

In the rig the drafter is always random: `rig/launch.sh:118` passes `--speculative-draft-load-format dummy`, and
RIG_SEED_DRAFT only makes the random draw tree-independent (`research/b119/shim` -> `rig/shim/sitecustomize.py:2096`).

A random drafter's proposals almost never equal the target's argmax. So in a, c and d practically every verify step
commits exactly one token, the bonus from row 0. `lookup_steps.py steps` should show about 1.00 tokens per step; if it
does not, the argument below weakens in proportion.

**L1d proves:**
- (a) for **row 0 only**. Row 0's argmax, and its logprobs to within the rounding floor, do not change when rows 1-7
  carry other junk. That covers the anchor row's causality and any cross-row coupling seen from row 0.
- Note that with `--layernorm-sp-expert-replicas 1` this cannot be bitwise. Decode replica moves depend on every row's
  routing (audit R2), so a nonzero max |dlogprob| in a-vs-d is expected and is not a causality bug.
- Its tree differs from a's too, so tree rounding and drafter rounding are confounded.

**L1d does not prove:**
- (a) for rows 1-7: their logits are never emitted.
- (b): no proposal is ever accepted, so no position is computed behind accepted rows.
- (c): every position is row 0 of its block in every run, so the alignment never differs between the runs compared.

The e/f dummy-weight pair is the only existing step where accepted rows occur (lookup hits on repetitive dummy text).
It compares a row >= 1 computation (f) against a row-0 one (e), so it touches (b) and (c). But it is on dummy weights,
and dummy weights are blind to expert values. Its replies are degenerate, with huge margins, so it is a weak (c) test.
The s/t simulated-acceptance pair fakes acceptance (`dflash_worker_v2.py:2393-2408`) and says nothing about (a)-(c).

## The test: oracle proposals behind a shared cached prefix (4-rank functional rig)

Idea: replace the drafter's proposals with known tokens so that, per request:
- rows 1..k carry the target's own reference continuation (accepted),
- rows k+1..7 carry seeded junk (rejected),
- and the junk can be changed while the accepted rows stay the same.

All runs of one prompt go to one server, one at a time, after a warm request. They then share the radix-cached prompt
KV bit for bit, which removes the rig's prefill noise from the comparison.

### Shim (rig-only)

Add a block to `research/b119/shim/sitecustomize.py` (or a b121 copy), gated by `B121_ORACLE=<dir>`. It wraps the
same hook B119_DRAFTS already uses: `DFlashVerifyInput.prepare_for_verify` (shim :20-44). At entry, before the
original:

- `self.draft_token` is a view of the worker's `_draft_block_tokens_buf`, which is also `candidates` for the accept
  (`dflash_worker_v2.py:2946-2959, 3057`). So an in-place write changes what is verified and what is accepted, and
  nothing else.
- For each lane `b` of `batch.reqs` whose `rid` matches `b121|<case>|k=<k>|seed=<s>`, take:
  - `s = self.positions[8*b]` (the anchor position, on device);
  - `ref` = the int64 token list `<dir>/<case>.ids` (prompt + reference reply), loaded once per rid and uploaded once.
- Set row r (1..7) of lane b, all as GPU ops with no host sync:
  - `r <= k`: `ref[s + r]` (or junk past the end);
  - otherwise `junk = hash(seed, s, r) % V`, bumped by 1 if it equals `ref[s + r]`.
- Also append `(rid, s)` per step to `<dir>/steps-rank<r>.txt`. The `.item()` sync is fine on the rig. This gives the
  row each position was committed at, and every rank's file must be identical.
- Lanes without a b121 rid are left alone.
- Every rank computes the same proposals (same files, same rids). Keep `B119_DRAFTS` on to verify that, as L1b does.

Server: the candidate tree, `SGLANG_OPT_DFLASH_LOOKUP=0` (the shim owns the proposals), `NO_HICACHE=1` (the judge
has none), `ACC_LEN=""`, radix cache on (the default), CUDA graphs on (as on the judge). Run two servers:
- **S0**: no `--layernorm-sp-expert-replicas` (no replica rows), for bitwise criteria;
- **S1**: `--layernorm-sp-expert-replicas 1` (the judge's), for magnitudes and as the positive control.

### Requests per prompt (greedy, `ignore_eos`, `return_logprob`, `top_logprobs_num` 20, 200 new tokens, sent one at a time)

Prompts:
- P1-P3: 3,000-5,000 tokens each (e.g. the client's F2 / T1a prompts). They must be longer than 2,048, so that the
  sliding window is live and its start crosses block boundaries.
- P4: a chat-template prompt whose reply under `ignore_eos` passes an `<|eot|>`, like H1, to cover the observed case.

| order | rid case | k | seed | purpose |
|---|---|---|---|---|
| 1 | W | 0 | 1 | warms the radix cache (not compared: its last prompt token is part of the big prefill) |
| 2 | Ra | 0 | A | row-0 reference; the client writes its reply as `<case>.ids` before step 5 |
| 3 | Ra2 | 0 | A | identical repeat: determinism floor |
| 4 | Rb | 0 | B | row 0 with other rows 1-7 |
| 5, 6 | X3a, X3b | 3 | A, B | rows 0-3 accepted, different rows 4-7 |
| 7, 8 | X6a, X6b | 6 | A, B | rows 0-6 accepted, different row 7 |
| 9 | X7 | 7 | - | full acceptance: bonus from row 7 |

### Criteria

"Bitwise" means equal ids, and equal fp32 values of all 20 top logprobs, at every output position.

- **C0** Ra vs Ra2 must be bitwise, on S0 and on S1.
  - If not, the rig is nondeterministic even at a fixed input. Every "bitwise" below then becomes "within C0's max
    |d|", and the run is weaker.
- **C1 (a) for row 0**: Ra vs Rb must be bitwise on S0. On S1, differences are allowed only at the rounding level (R2);
  report max and p99 |dlogprob|.
- **C2 (a) for rows 1..k**: X3a vs X3b and X6a vs X6b, on S0:
  - the steps files must be identical (same committed lengths, so the same rows);
  - every position must be bitwise equal.
  - Any difference on S0 is a real dependence of a committed row on a later row.
- **C3 (b) + (c)**: X3*, X6* and X7 against Ra. Here the same positions are computed at rows 1..7 instead of row 0.
  - Ids must be equal, except at positions where Ra's top-1 / top-2 gap is below 0.05 nats.
  - |dlogprob| must stay at rounding size (report max and p99; expect around 1e-2 or less, from R1).
  - **Fail**: any differing id where Ra's gap is > 0.25 nats, or |d top-1 logprob| > 0.1 at any position.
- **C4 positive control**: S1's C1 / C2 should show nonzero |d| somewhere, because replica moves see the junk rows'
  routing. That shows the comparison is sensitive at the bit level.
  - Check `RIG_LOG_REPLICAS=1` lines to see that moves happened.
  - If S1 is also exactly zero everywhere and no move was logged, the sensitivity is unproven. Say so; do not count it
    as a pass.

Cost: two servers of about 12-15 min each on the 6-layer model (4 prompts x 9 requests x 200 tokens, mostly 1
token per step), plus about 2 min of CPU compare. It goes through `rig/gpu_slot.sh` like every L1 step.

## E. Single-GPU discriminator for the observed eot divergences (rig/real, TP1, eager)

Use the same hook on `rig/real` (`rig/real/launch.sh`), combined with the pager's own `rig/real/sitecustomize.py`,
with `RADIX=1` and the lookup off.
- `RADIX=1` matters because rig/real's default disables the radix cache. ON and OFF were also separate servers, so
  their prompt KV came from two separate, non-reproducible prefills.
- Here every request after the warm one reuses one prefill.

Use the OFF reply and the ON reply of one divergent call from the existing recordings. Call P the divergence position, OFF token X, ON token Y. Then, on one prompt and one server:

1. W, warm (k=0).
2. R (k=0, `max_new_tokens` = P + 8). Row 0 at every position. Record R's token and margin at P.
3. X7: oracle reference = the ON reply, k=7, the same length. P is now computed behind accepted rows, with Y proposed
   at the row after P's deciding row.
4. X7cut: the oracle reference = the ON reply only up to P-1, and junk from P on. The block alignment is the same as
   X7's up to P, but the proposal at P is not Y.

Reading:
- **R = X, X7 = X**: no dependence. The original divergence was context drift from non-shared prefill.
- **R = X, X7 = Y, X7cut = X**: the token at P depends on the proposal **at a later row**: (a) is violated, a real bug.
  Dump the per-layer hidden of the deciding row in X7 vs X7cut to localise it.
- **R = X, X7 = Y, X7cut = Y**: the token depends on the **alignment** (row k vs row 0) beyond rounding, which is (c).
  Compare the deciding row's per-layer hidden with R's to find the first layer that moves.

Cost: about 3 requests of P + 8 tokens behind one cached prefill of the prompt (one prefill of minutes on rig/real,
then the decode of about P tokens at eager speed). This runs before any rerun of the full ON/OFF replies.
