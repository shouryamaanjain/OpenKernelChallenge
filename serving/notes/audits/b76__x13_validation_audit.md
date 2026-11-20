# Batch 76 job 1: independent audit of X13's (677b80aa) rig validation

**Tool:** `research/b76/audit_run.py RUN_DIR --out STEP.out`. It reads files only and reports:
- tracebacks, separating shutdown-only ones;
- distinct warning / error lines;
- refusals, retractions and aborts;
- host-tier lines;
- replica fills per rank and hash agreement;
- o_proj exchange and lending lines;
- per-turn cached / completion counts;
- cache files built after ready (cold runs).

**Baseline:** V9's runs (`shape-snap-V9-eager`, `-c16`, `-cold2`). Their only tracebacks are the two shutdown-time
`CancelledError` ones that every server stop leaves. V9's cold ladder built only stock artifacts while serving:
- 1-user rung: `write_req_to_token_pool_triton`, `assign_req_to_token_pool`, DFlash `_fused_norm_rope_kernel_stacked`;
- 4-user rung: `_small_copy_kernel` ×6, `assign_req_to_token_pool` ×2, `get_and_clear_swa_pages_kernel`,
  `_gathered_softcap_logits_kernel`.

## Queue j: identity block (logs `rig/logs/x13id-*.out`)

| Step | What was proven | What was not |
|---|---|---|
| Expert tree compare (X12 dump, X13 check) | **Bit-identical results:** 29 cases, every row identical, largest row error 0.<br>**Builds hit:** rows8 (8 tokens: #2, #7, #27), rows32 (32 tokens: #14), full (512 / 1,024: #3, #8, #18), route_rows (1,025-20,000 rows).<br>**Edge cases:** one expert taking every row, no local route, all 8 routes local (131,072), masked ids on ranks 1 / 5, the same 16K case twice. | No replica table in this test (covered by the fuzz). |
| Sequence fuzz, hashed across the trees | **Bit-identical across the trees:** 20,000 calls hash identical X12 / X13, and 1,999 reference replays came back bit-identical.<br>**Coverage:** "tree with replicas: True"; calls by kind: random 2,397 (with in-place tables), recorded 8,421, masked 4,112, borrowed 3,491, none 768, one 811.<br>**No failures:** 0 hang / mismatch / non-finite lines. | Count of table-carrying calls not printed (the reference set includes "random ... table" calls). |
| Attention dump / check | **Bit-identical:** 22 / 22 cases, B = 1-32, sliding and full.<br>**Kernels:** lean8s (sliding B ≤ 3); attn8 (sliding B ≥ 4, full B ≤ 2); attn8w (full B = 3-32, 9 cases: the item-(f) path); both norm-lane widths.<br>**Also:** caches byte-identical, graph replay, deterministic. | attn8w on a sliding layer: impossible by construction (new CHECK_HOST). |
| Replica check (X13 alone, against its reference) | 96 steps, 0 failed, 836 moves, max error 2.5e-3. Controls caught 1,195 / 1,202, the same as the earlier replica checks. | Not a cross-tree compare (by design). |

## Queue j: first shape step (Nov 18 flags, 4 replica rows, KV = 130,000, 74,160-token first turn)

**Proved nothing: rig OOM at the first 16K chunk.**
- `torch.OutOfMemoryError: Tried to allocate 1.25 GiB ... 1.00 GiB free`, at `layernorm_sp.sp_exit_gather`
  (`muse_spark.py` L1605), on TP0 and TP3. The other ranks then die on ncclRemoteError.
- Free at ready: 10,459 MiB, against V9-cold2's 12,613 in the same setting. The difference is the 4 replica rows on 4
  ranks sharing one card.
- **Rig capacity, not a tree bug:** the rig's pool is a fixed token count, so the rows come out of activation room.

**Before the OOM:** 20 replica fills (5 layers × 4 ranks), each of the 5 table hashes on all 4 ranks; lending 10
stages, 62 loans.

The coordinator replaced the rest of the queue with queue k (resized pools, 640-row prefill graphs).

## Queue k (resized): steps as they land

| Step (log) | Proven | Not proven |
|---|---|---|
| 1. shape-X13 rep4: Nov 18 flags, 4 replica rows, KV 100,000 (`shape-snap-X13-rep4`, `shape-X13.out`, 11:57) | **Clean.**<br>- **Rungs:** 1 user (74,160-token first turn), 13 / 13 requests; 4 users (13,000), 52 / 52.<br>- **Server log:** 0 non-shutdown tracebacks (the 2 are the stop's `CancelledError`). Warnings are only the stock CustomAllReduce (PCIe) and dtype-mismatch ones. 0 refusals, 0 retractions, 0 aborts.<br>- **Replicas:** 20 fills (5 layers × 4 ranks), each of the 5 hashes on all 4 ranks, 20 rows filled per rank (5 × 4).<br>- **Flags:** o_proj exchanges 0 (right for Nov 18 flags); lending on (10 stages, 62 loans, 8 borrowed).<br>- **Replies:** every completion exactly 220 tokens; no later turn lost its prefix.<br>- **Memory at ready:** 16,534 MiB per rank, 13,797 free. | **Memory at the end:** not logged.<br>**Peak KV use 0.95** of the 100,000-token pool, in the 1-user rung: the rig pool is sized to the 74K prompt, not a finding.<br>Host-tier lines present (18): expected with the Nov 18 flags. |
| 2. shape-X13o op2: Nov 19 flags (o_proj + 2 replica rows), KV 95,000 (`shape-snap-X13-op2`, `shape-X13o.out`, ~12:08) | **Clean.**<br>- **Rungs:** 1 user (74,160), 13 / 13; 4 users (10,000), 52 / 52. Prefill batches include 5 full 16,384-token chunks.<br>- **Server log:** 0 non-shutdown tracebacks; only the stock warnings; 0 refusals / retractions / aborts.<br>- **Replicas:** 20 fills, 5 hashes all on all 4 ranks, **10 rows per rank (5 layers × 2: R = 2 as configured)**.<br>- **Flags:** **o_proj exchanges logged (max count 10): present, as they must be with Nov 19 flags**; lending on (10 stages, 64 loans, 8 borrowed).<br>- **Replies:** every completion exactly 220 tokens; no lost prefix.<br>- **Memory at ready:** 16,592 MiB per rank (+58 over step 1: o_proj full weight minus 2 replica rows, at this rig's 5 layers), 13,563 free. | **Memory at the end:** not logged.<br>Peak KV 0.89.<br>**Wall time per rung (283 s) is half of step 1's (577 s):** the rig's discrete speed levels make it not a finding, but worth a glance if you compare rungs. |
| 3. Replica chain, queue l (`chain-X13-rep.out` / `.summary`, 13:23-14:04) | **R1 kernel:** 96 steps, 0 failed, 836 moves, max error 2.5e-3; controls caught 1,195 / 1,202, the same as the identity block.<br>**R2 pair** (2 rows against off, real weights): first tapped layer within rounding, prefill dumps bit-identical 14 / 14. Both controls caught (empty rows on rank 1, empty table on rank 1).<br>**R2 b-server log:** 1 traceback, the stop's `CancelledError`; no OOM, NCCL warnings or illegal-address lines; 20 fills, 5 rows per rank, 5 hashes, each on all ranks. | **R3** (4 rows, real pair) was **stopped by hand at 14:04:36**.<br>- Side a: ready after 191 s, 14 hidden dumps, only the stop's traceback.<br>- **Side b printed nothing beyond its env / command header in the 290 s before the stop.** The stop explains the missing `verify.pt`. A launch waiting on the GPU lock or memory would look the same. If R3 is rerun, watch that side's startup. |
| 4-11. Fuzz, W chain, o_proj replica chain, 16-user rungs, no-tier rungs, cold ladder, eager rungs | | **Not run:** queue l was stopped, and the Nov 18 tree became CE1 (X14 + timed warm-up + pulled qkv gather). |

## Summary against the brief's items (X13 677b80aa)

| Item | Status |
|---|---|
| (a) Identity tests real | **Proven** (queue j block) |
| (b) Server logs | **Proven clean** for steps 1, 2, R2 b and R3 a: only the shutdown `CancelledError`, the stock CustomAllReduce / dtype warnings, 0 refusals, 0 retractions, 0 aborts. Not proven for steps 4-11 (not run) |
| (c) Replica fills | **Proven:** each layer on each rank, one hash per layer on all ranks, in both flag sets (Nov 18: 4 rows per layer; Nov 19: 2) and in R2 |
| (d) o_proj and lending | **Proven:** o_proj exchanges only with Nov 19 flags (step 2), none with Nov 18 (step 1); lending loans in both |
| (e) Cold-ladder artifacts against V9 cold2 | **Not proven** (not run) |
| (f) No-host-tier rungs | **Not proven** (not run): hicache activity, cached tokens, re-prefills in the 16-user small-pool rung |
| (g) Memory | **At ready:** 16,534 MiB per rank (Nov 18 flags), 16,592 (Nov 19). **At the end:** not logged, so not proven |
| Replies | **Proven:** every request in steps 1-2 returned exactly 220 tokens, and no later turn lost its prefix |

**For CE1:** run `research/b76/audit_run.py` on each step's run directory and `.out` file; the checks are the same.
- Item (f) needs the no-tier rungs: the tool reports hicache lines, retractions, aborts and lost prefixes per rung.
- Item (e) needs a cold run plus a V9-cold2-style baseline.
