# Upstream sweep 20 (2026-11-14): PRs merged since 2026-10-28 or updated since 2026-11-13

Method: `gh search prs` (updated >= 11-13, merged >= 10-28) for the listed terms (raw: search_raw*.txt), plus a
blobless shallow clone of upstream main (upstream_clone/, HEAD 6de483b3, 2026-11-15 00:29 +0800) with a path-filtered
`git log 297e54fd..` over muse_spark*, dflash*, layernorm_sp, eplb/, schedule_policy, prefill_delayer,
flashattention_backend.py and mem_cache hicache/radix/host-pool files. Diffs are in pr<N>.diff. "applies" means
`git -C serving/sglang apply --check` at 297e54fd: "src" means only the python/sglang/* hunks (test hunks fail).
Gains assume the judge setup: greedy decoding, TP8/EP8, DFlash, FA3 target, hicache write_through, no unified memory.

## Table (the >=1% items first)

PR | state | area | gist | gain | applies to 297e54fd
---|---|---|---|---|---
50432 | open (upd 11-14) | muse hook / SWA radix | stops the Muse hook forcing `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=0`; with it off, SWA keeps window KV for whole cached prompts and reusable prefixes stop matching once SWA is tight | >=1% plausible (unverified; depends on how tight SWA is at ratio 0.15) | src yes (1-line hook change)
50059 | open (upd 11-14) | unified radix SWA | single-chunk prefill on an SWA branch point also inserts the prompt end in the same checkpoint; otherwise multi-turn convos lose the prefix every later turn | >=1% plausible, mainly paired with 50432 | src yes (+10 lines)
48950 | open (upd 11-13) | hybrid SWA HiCache | `--hicache-swa-host-ratio` (the host SWA tier is otherwise sized by the device ratio), rank-synchronized host-memory preflight, NVFP4 KV on SWA | <1% (>=1% only if host reloads happen at 32 users and miss on SWA) | no (field_order.py conflict)
48751 | merged 11-05 | eplb | draft-worker forwards run under `disable_this_region`; a disabled pass skips reset/collect | <1% direct; protects wt-eplb's recorder from DFlash draft passes | yes (clean)
48784 | merged 11-07 | eplb | vectorizes the static per-rank dispatch-map build | <1% (host time per rebalance) | yes (clean)
44823 | merged 11-12 | scheduler | parks a chunked-prefill continuation when its chunk or KV budget is spent | <1% | no
47308 | open (upd 11-14) | scheduler (SPF) | SPF reservation checked against both token budgets | none (SPF not used) | no
49658 / 49649 | merged 11-13 | scheduler (SPF) | opt-in SPF aging; L3 prefetch staged counted as cached | none | n/c
48409 | open (upd 11-14) | schedule_policy | fixed-batch bounded LPM | none (LPM fallback only above 128 waiting) | no
50088 | open | scheduler load | counts the unprefilled part of a chunked request for DP routing | none (no attn-DP) | n/c
49633 | merged 11-13 | hicache | host-index H2D staged in pinned memory (kernel io backend) | none (write path keeps CPU indices for staged JIT; no host loads) | no
50469 | open (upd 11-14) | hicache write_back | eviction copies fenced on the forward stream rather than blocking the scheduler | none (we use write_through) | no
49666, 49917, 49644, 50181, 50236 | merged 11-13 / open | hicache buffer_only | buffer-mode load-back fixes and perf | none | n/c
49906, 49641, 49992 | merged 11-13/14 | unified radix SWA | PD unpublished-prefill SWA free; Rust TreeCore tombstone clamp; joint Full/SWA eviction walk | <1% (correctness) | n/c
49477 | merged 11-13 | FA3 backend | tree-attention (topk>1) metadata kernel | none (DFlash verify is linear) | n/c
50260 | merged 11-13 | FA3 packaging | FA3 served from a separate sgl-fa3 wheel | none (do not backport) | n/c
47267 | merged 11-12 | dflash | candidate top-k gathered over the lm_head shard group | none (greedy) | no
49775 | merged 11-13 | draft KV sizing | fused draft KV region sized in the resolved dtype | none (bf16 draft KV) | n/c
46186, 48949, 48367, 50400, 50244 | merged / open | spec sampling | radix top-k verify probs, tiled reject sampling, Gumbel draft, top-k verify | none (greedy) | n/c
46781 | merged 11-14 | spec | non-blocking MRoPE delta H2D | none (Muse text path has no MRoPE) | n/c
49664, 49621, 49665, 50232, 50005 | merged / open | dflash (Kimi SWA-MLA draft, PD, PP) | other models / PD | none | n/c
50065 | open | muse_spark | expert TP (`--ep-size 1`) for NVFP4 | none (8x per-route comm; dropped earlier) | n/c
50299, 50210 | open | spec | startup validation of DFLASH step counts / draft windows | none | n/c
47201 | merged 11-04 | spec plugin | NVIDIA provider bindings (EAGLE/DSpark) | none | n/c
48988 | merged 11-07 | radix | Rust TreeCore for torch 2.15 images | none (judge torch 2.14.1 is supported) | n/c
47295, 49263, 50281, 50313, 49631 | merged / open | startup / host | graph upload, GC pause, warmup, snapshot lock | none | n/c
Already covered by earlier sweeps (no new revisions of interest): 48947, 47765, 47685, 47678, 50213, 50508, 47636, 47517, 47174, 47097, 49139, 46930, 48111, 47200, 47512, 47641, 46724, 45876, 38565.

## Dossiers

### #50432 + #50059 (SWA prefix retention for multi-turn)
- What: base `arg_groups/muse_spark_hook.py:24` sets `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=False` when
  the env var is unset (global default True, `environ.py:728`). That gates `free_out_of_window_slots` in
  `unified_radix_cache.py:1211-1220` and `:1363`. With it off, cached prompts keep SWA KV for their whole length, so
  under a tight SWA pool, eviction tombstones the SWA at the branch point and prefixes stop matching. #50059 fixes the
  single-chunk prefill branch-point case, which becomes more common once out-of-window freeing is on.
- Numbers claimed: issue #50416 (Muse Spark Open, MI450 TP8, ratio 0.1, chunk 16384, AgentX replay): prefill tokens
  served from cache 0.1% (flag off, replay stalled) vs AgentX cache hit 0.969 (flag on). In-tree cookbook
  `docs/src/snippets/agentx/meta-models/muse-spark-open.jsx:658` sets it to "1" for one recipe (null elsewhere).
  #50059 reports GSM8K parity and an AgentX replay on DSv4.1-Flash/MI355X (speed numbers are in the PR body).
- Why it matters here: we run `swa-full-tokens-ratio=0.15` (the stock 0.8 is much looser), so SWA is now the tight
  pool. Earlier rig finding: SWA exhaustion collapses prefix hits and truncates replies.
- Files: muse_spark_hook.py (1 line), unified_radix_cache.py (+10). Both apply to base (src). Lossless: changes
  only which KV is cached, not the forward.
- Risk: the reference launcher set it off on purpose (the issue asks whether that was for HiCache). If the chat
  template re-renders earlier turns (for example, drops reasoning), matches can end where SWA was freed, and hits
  can fall. Validate on the rig with a recorded multi-turn replay at 32 users and ratio 0.15
  (`SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`, which the hook respects). Compare cached_tokens and
  TTFT with and without #50059, and run the short-output and KL gates.

### #48950 (only if host reloads show up)
- Adds `--hicache-swa-host-ratio` so the host SWA tier is not capped by the device ratio. It also takes one
  rank-synchronized host-memory snapshot (fixes "Not enough host memory" with a large hicache-size). Lossless.
  Conflicts in field_order.py, so a manual port would be about 100 lines. Worth doing only if a 32-user replay shows
  host-tier prefix misses.
