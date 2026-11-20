# pr20: per-step decode-glue backports (base 297e54fd, v0.5.23)

Legend: **V** = verified (read in the PR diff or in `wt-next/python/sglang`, paths below are there unless marked);
**C** = claimed in the PR text; **E** = estimate. "worker" = `srt/speculative/dflash_worker_v2.py`. wt-next does not
modify the worker, `dflash_utils.py` or `spec_utils.py`, so base line numbers = wt-next line numbers for those (V,
`git diff --stat`).

## Judge-path facts that decide everything below (V)
- Greedy TP8 verify: `_can_skip_verify_logits` (worker:629-647) -> `target_lp.deferred_argmax` (worker:2887-2893;
  `layers/logits_processor.py:1103-1119`: `softcap_row_argmax` + eager all-gather + argmax/gather) -> greedy branch of
  `_accept_block` (worker:2225-2248): `_tp_sync.sync(DFLASH_ACCEPT_GREEDY)` (:2229) + one Triton accept kernel that
  also writes `new_seq_lens`.
- The selector (sampled) branch (worker:2199-2211) runs only when `_selector_sample` is set, which happens only for
  not-all-greedy batches (worker:2736-2745). It is dead code on a greedy judge.
- `SGLANG_SIMULATE_ACC_LEN` overwrite (worker:2268-2283) runs only when the env var is set: the rig sets it
  (`rig/launch.sh:70-71`, token mode `fixed`), the judge does not.
- Context projection = `project_target_hidden` (`models/dflash.py:855-876`), called from the draft-KV write
  (worker:1929) after accept. In wt-next our own `SGLANG_OPT_DFLASH_SPLIT_FC` (default True, `environ.py:1578`,
  `dflash.py:777-796`) makes it a 1/8 `ColumnParallelLinear` GEMM + **multimem all-gather** + RMSNorm on TP8. On the TP1
  rig it is the full 671 MB GEMM (233 us, ANATOMY App. A #252).
- **`SGLANG_SPEC_TP_SYNC` is still `"all"` in wt-next** (`environ.py:1591`), so the per-step NCCL broadcast of
  `target_predict` (worker:2229) still runs. #48111 (pr15 dossier) is not in this tree.

## 1. #48948 dflash: side-stream context projection + one-kernel verify commit (OPEN, not merged; +674/-12)
(a) Two opt-in pieces (V diff):
  - `--speculative-dflash-overlap-ctx-projection`: after the logits gather/deferred argmax is queued,
    `_start_ctx_projection` runs `project_target_hidden` on a side stream (event in, `record_stream`, event out).
    `_take_ctx_projection` in the KV write joins it and uses the result only for the same tensor object; otherwise it
    projects inline. Skips during capture or on empty input; on any exception the overlap turns off.
  - `SGLANG_OPT_DFLASH_EAGER_COMMIT` (default off): one JIT kernel for the selector-branch commit, optionally carrying
    rank 0's accept/bonus over the custom-AR-v2 push plane instead of 2 broadcasts.
  - Author's numbers (C, GB300 TP4, Muse NVFP4): accept-to-next-step stretch -29/-47 us at 4/32 req (both pieces,
    sampled); projection overlap alone -17/-18/-36 us at 1/4/32 req, "within noise at 1 req", <=0.2% of a step. Whole
    step -0.3..-0.9% greedy. Commit alone: 5 kernels -> 1 (333-344 -> 114-120 us host).
  - Issuing the projection before the gather delayed the collective (65 -> 163 us) because the GEMM fills every SM.
(b) Code exists: projection at worker:1929, hidden block :2976-2981, write :2986-2992, gather :2887-2898 (V).
  **Eager commit: does nothing for us** (V: selector branch only, see facts). Its exchange also needs the post-base
  push-plane epoch (#49365), so not ported.
(c) Lossless: same call on the same input object, so bit-identical (C; V that the code path is unchanged). Graphs:
  the verify tail is eager; `_start` returns under capture. The aux hidden buffer is reused by the next target replay,
  but the join runs in the same step before the write, so the ordering is safe (V).
  **Risks specific to us:**
  - With SPLIT_FC the side stream carries a multimem all-gather, a cross-rank collective. Upstream tested only a
    replicated fc (#45895 is still open). The 1-GPU rig cannot exercise this, because the gatherer is off at world 1.
  - With TP_SYNC `"all"`, the main-stream NCCL broadcast runs while the side GEMM fills the SMs. That is the same
    collective-delay hazard the author saw, so ship only after #48111.
(d) `pr48948.diff` fails on base (field_order, environ, worker, tests). **`pr48948.sidestream.rebased-on-base.diff`**
  (side-stream half only: worker + server arg in `fields/spec.py` + `field_order.py` + docs; 96 +/- lines) passes
  `git apply --check` on base (rc=0), and the touched .py files byte-compile. It avoids the regions wt-next changes
  (field_order:323/546, environ). No post-base dependency. Unit tests not ported.
(e) E for a real H200 rank. The side work G is GEMM (84 MB of weights) + gather + norm: about 28-32 us at 8-128 rows
  and 45-50 us at 256 rows. The overlap window W is host time from the new issue point to the old one: Triton accept
  launch about 10-12 us (C #47765 table) + Python, so about 20-30 us (40-50 us with TP_SYNC "all"). The side-stream
  bookkeeping adds about 8-15 us of host time, and the tail is CPU-bound (ANATOMY App. A: 2-3 us gaps). Saved per
  step is about min(W, G) - overhead: **1 / 4 / 16 / 32 req: ~5-15 / 5-15 / 5-15 / 10-20 us**. On the rig about
  30-35 us, which overstates it because of the 233 us GEMM.

## 2. #47765 dflash: fused simulated-acceptance overwrite (MERGED 2026-11-12; +457/-13)
(a) The `SGLANG_SIMULATE_ACC_LEN` overwrite becomes one JIT kernel (V diff), replacing:
  - 4 `fill_` in fixed mode, or 6 ops in real-draft-token mode;
  - the 2-op `new_seq_lens` recompute, since the kernel rewrites the Triton `new_seq_lens`;
  - the full-vocab argmax over all rows, which becomes an argmax of the forced row only.
  C: 2.9-63.9 us per round cheaper on B200; the kernel takes 1.9-2.6 us; byte-identical in 938 cases; end to end
  unresolvable (<1%).
(b) Code exists: worker:2268-2283, `dflash_utils.py:850-889`. **It does nothing on the judge** (env var unset). On the
  rig it removes ANATOMY's 6 sim-only 1x1x1 ops (App. A #245-250: 4 fills + cast + add) for 1 launch.
(c) Bit-identical (C, 938 cases). In my rebase the forced-row argmax stays `torch.argmax` (base semantics, same tie and
  NaN rule). No graph change (eager tail).
(d) `pr47765.diff` fails on base: `dflash_utils` imports `sampling_argmax` (#47512) and takes a `generator=` argument
  (#48298), both post-base. **`pr47765.rebased-on-base.diff`** (kernel, wrapper and registry verbatim; utils + worker
  by hand; 275 +/- lines) passes `git apply --check` on base (rc=0) and drops both dependencies. Test file not ported.
(e) Judge: 0 / 0 / 0 / 0 us. Rig: about 5 launches x 3.9 us, about 15-20 us per step at every load (E). That makes
  the rig's accept tail about 20 us closer to the judge's. Use it if rig timings must match the judge, not for score.

## 3. Other merged PRs after 2026-10-28 (searched: dflash, speculative, spec decode, verify, accept, metadata, overlap
scheduler, host/cpu overhead, d2h, sync, graph capture, logits, sampling, eagle, draft, launch overhead, page table,
argmax, glue, host sync, fast path; `softcap`/`fuse`/`stream` hit the search rate limit). None is >= 20 us/step on our
path, so no further diffs.
- #48111 TP_SYNC default "init" (pr15 dossier): **1 line, ~10-20 us GPU + 20-40 us host per step; still missing from
  wt-next** (V environ.py:1591). Best us/line here; also a precondition for #48948.
- #47678 bulk decode-prep fill: host only, hidden by overlap (pr15). #47685 KV page top-up: no-op at page_size 1 (pr15).
- #47200/#47201 generic spec fast paths, #47676 padded replays via the metadata glue graph, #48831/#47627/#48833 DSpark
  glue: 0. The glue graph is force-disabled for DFlash at base (V `decode_cuda_graph_runner.py:548-556`; host-fed
  plans would freeze).
- #47542 SWA-tail alloc without host sync: 0. `alloc_extend_swa_tail` is only called from PD decode and NPU (V grep).
- #48450/#48496/#48852 unified-pool lazy-free ordering: 0. It is a fix chain for a post-base regression (C).
- #47550 metadata via fill kernels: 0 for decode verify. It covers DP-attention/extend metadata and is off by default (C).
- #48367 Gumbel-max draft sample, #46186/#48949/#50400/#41916/#38565 sampled-verify paths: 0 under greedy (C/V).
- #48487 sampler all-reduce at tp=1, #46781 MRoPE H2D, #48734 EAGLE draft loc, #44115 FlashInfer, #49524 multi-node: 0.
- #47267 candidate top-k shard group: 0. The Muse head is vocab-parallel (C).
- #47683 tiny-GEMM templates: not wired for Muse and per-layer, not glue. A possible tool for the T<=8 router (E18-5
  #7), but it changes numerics.
- #48298 SIMULATE draw from the server seed: rig only. It is the upstream prerequisite of #47765, dropped in my rebase.

## 4. Own idea surfaced by this pass (E)
The projection is acceptance-independent: it projects all bs x 8 rows, and acceptance only selects rows at the write.
So it can be **captured in the target-verify graph** after the aux pack, on a forked capture stream beside the LM-head
GEMM. That removes its 3-4 eager launches and the side-stream bookkeeping. Estimated 10-25 us per step at all loads,
about 40-80 lines, bit-identical if cuBLAS picks the same algorithm for the same shape. It shares HBM bandwidth with
the LM head, so the gain is launch latency, not bytes.

## Ranking (us saved per step on the judge / changed lines)
| # | Item | us/step 1/4/16/32 | lines | us per line | status |
|---|---|---|---|---|---|
| 1 | #48111 TP_SYNC "init" (or "rng") | 30-60 all loads (E, pr15) | 1 | ~30-60 | V applies; not in wt-next |
| 2 | Own: projection inside the verify graph | 10-25 (E) | ~40-80 | ~0.3 | idea |
| 3 | #48948 side-stream half (after #1) | ~10/10/10/15 (E) | 96 | ~0.1-0.15 | V applies; multimem-on-side-stream untested |
| 4 | #47765 sim overwrite | 0 judge (rig 15-20) | 275 | 0 | V applies; rig fidelity only |
| 5 | #48948 eager commit | 0 (greedy) | ~500 | 0 | not ported |
| - | rest of section 3 | 0 | - | - | - |

Files: `pr48948.sidestream.rebased-on-base.diff`, `pr47765.rebased-on-base.diff`, upstream `pr48948.diff`,
`pr47765.diff`, `pr*.json`, `search_merged.txt`, generator `tools/build_rebased.py` (`python3 -I build_rebased.py
<base> <pr20>`), and scratch copies in `scratch/a|b`.
