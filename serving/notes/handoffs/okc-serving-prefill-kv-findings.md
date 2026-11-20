---
name: okc-serving-prefill-kv-findings
description: "OKC serving - where the judge workload's time really goes (first-turn prefill, HiCache write-through stalls, KV evictions) and the two launch flags that fix it"
metadata:
  type: project
---

Found 2026-11-12 from the first three judge checks and a local nsys profile (`rig/prof_prefill.sh`, `rig/prof_gaps.py`, `rig/prof_report.py`; rig server with `RIG_WRAP="nsys launch --session-new=rig -t cuda --cuda-graph-trace=node"`, `MODEL_SUFFIX=-rank RIG_SHARE_EXPERTS=1 CHUNKED_PREFILL=16384`).

**Workload** (judge JSON `shape`): 13 turns per conversation, first turn 74,160 prompt tokens, +753 new tokens per later turn, 220 output tokens, acceptance ~3.9 at N=8. 2 conversations per slot at 1/4/16 users (3 reps at 1 and 4), 1 at 32.

**GPU-time shares, my estimate (first-turn prefill / later-turn prefill / decode):** 1 user 27/7/66, 4 users 47/13/40, 16 users 61/16/23, 32 users 66/17/17. Stock first-turn prefill = 5.25 s per conversation (TTFT p90 84 s at 16 users = 16 queued prefills).

**HiCache write-through stall.** The judge line has `--enable-hierarchical-cache --hicache-size 160`; the default `--hicache-write-policy write_through` copies every prefilled token to host memory with ~6 tiny synchronous DtoH memcpys per token (3 pools x K/V, page size 1): 445,703 copies for one 74K prompt, ~1.6 s of the 5.25 s (kernels 13 ms per layer per 16K chunk account for the rest: MoE ~7, dense ~3.4, attention ~1.9 avg, misc ~1). Local rig: 74K first-turn TTFT 3.20 s -> 2.32 s with `--hicache-write-policy write_back` (writes only on eviction). Only `--hicache-storage-*` is on the fixed-flag list.

**SWA pool waste / evictions.** `--swa-full-tokens-ratio` falls back to 0.8 for Muse (deepseek_v4 and inkling model overrides set 0.1). The sliding-window pool only ever holds ~2.2-2.8K tokens per running request (+ one prefill chunk), e.g. `#full token: 225330, #swa token: 8446` with 3 requests, so ~70% of KV memory is idle. Judge stock: full capacity 1,889,034 tokens (~22 conversations of 86K) < 32 conversations -> evictions and host reloads at 32 users (and finished-conversation evictions at 4/16 users). KV bytes per token per rank: full 16 x 256 B, SWA 46 x 256 B x ratio, draft ~2388 B: ratio 0.1 gives about 3.9M full tokens (2.07x), SWA 392K. With no evictions, write_back never writes at all.

**Why this mattered for our port:** check `40cbe1fa` (MoE kernel) lost 12.9 GB of weight memory to allocator-cached blocks (fixed with `torch.cuda.empty_cache()` after packing each layer; local load memory now equals the Marlin tree), KV capacity fell to 1.0M tokens, and later-turn TTFT p90 went to 6.3 s (18x stock) from reload thrash, while still scoring 1.169x. Watch `memory_usage.weight`, `token_capacity` and `ttft_later_p90` in every check JSON.

**How to apply:** candidate flags: `--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80` together with the run-copy backport in the patch (write_back is then unnecessary); validate on a check before relying on them; the scored TTFT gate is 2x stock per load. Prefill throughput matters as much as decode; the lookup extension and decode-only ideas are low value. Related: [[okc-serving-work-state]], [[okc-serving-track-facts]].

**First-turn prefill, one layer of a 16K chunk on one rank (H100, nsys of the TP1 rank rig, 2026-11-12):** Marlin gate/up 37.2 ms and down 20.3 ms at 8 routes per token (so ~7.2 ms for a real EP8 rank) + `act_and_mul` 1.0 + finalize 0.4; post-expert proj 1.23, pre-expert proj 1.5, qkv 0.76, o_proj 0.37 (cuBLAS, compute-bound, pre/post are replicated on every rank); attention 0.3 (sliding) / 4.4+ (full, grows with context); two `norm_residual` 0.53 each; router 0.19. Roughly 15.9 ms per layer-chunk for stock: MoE chain 55%, dense 24%, attention 10%, norms 10%. With the expert kernel (0.6x) about 12.4 ms.

**Decode at long context (16 requests x 74K context, same rig):** attention is only ~26 us per layer call on average (a full-attention layer ~130 us), so no hidden attention cost at long context; the step is MoE + dense + drafter/lm_head (the drafter and lm_heads are 4.1 ms per step at TP1 but TP-split on the judge). GPU 98% busy in decode.

**HiCache copy fix in code:** `kernels/jit/csrc/kvcacheio/staged_write_back.cuh::copy_page_first_pages_fallback` issues one `cudaMemcpyAsync` per page because the batched path needs pages >= 128 KB; upstream commit 83c934320e (AMD branch, 2026-11-06) merges contiguous host-page runs into one copy. Backported in `wt-moe`: 74K first-turn TTFT 3.20 -> 2.41 s locally with write_through unchanged (write_back: 2.32 s). Under forced evictions write_back and write_through are about equal (`rig/logs/h2-*.log`).

**Not worth it (checked):** `--prefill-decode-interval` only trades throughput for interactivity; porting the kernel-track attention kernel (attention is ~3-6% of a decode step even at 74K context).

**SWA pool sizing rules (measured on the rig 2026-11-12, do not go below them):**
- Running out of SWA pool does NOT queue: replies come back TRUNCATED (1-37 tokens instead of 220) and prefix-cache hits collapse (`rig/logs/f3-ratio002.log`, ratio 0.02 with 16 x 30K prompts). That would fail the judge's short-output gate.
- SWA demand = ~2.7K tokens per running request (window 2047 + the turn's new tokens) + ~2.1K per idle cached conversation + the WHOLE prompt of the one request that is mid chunked-prefill (its SWA KV is only trimmed when its prefill finishes: up to 74K here, up to 131K at full context). Judge peak estimate ~160K tokens.
- Judge KV budget ~30.57e9 B per rank; per full token 4096 B (16 full layers) + 11776 B x ratio (46 sliding layers) + 2563 B (draft KV). ratio 0.8 -> 1.90M full / 1.51M SWA (stock); 0.2 -> 3.39M / 678K; 0.15 -> 3.63M / 544K; 0.1 -> 3.90M / 390K. Full-pool demand at 32 users is 2.75M at the end of the run. Running out of the FULL pool is graceful (eviction + host reload).
- HiCache host pools: full host tokens = hicache-size bytes / (4096 + 11776 x ratio); the draft host pool is an extra full-host-tokens x 2563 B. Stock (160 GB, 0.8): 11.8M tokens + 30 GB draft per rank (the node has ~1.99 TB of cgroup memory for 8 ranks). With ratio 0.15 use `hicache-size=80` (13.6M tokens, 35 GB draft).
- Chosen flags for 2026-11-13 checks: `--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80`.

**More local findings 2026-11-13 (so these questions need no judge run):**
- Prefill chunk size (real-loader rig, single 74K prompt, warm): 8192 -> 1.40 s, 16384 -> 1.26 s, 32768 -> 1.29 s; graph-capture memory 4.9 / 8.9 / 16.8 GB. Keep the judge's 16384 (about 27 ms of host work per chunk boundary at TP1).
- write_back vs write_through after the run-copy backport: 2.32 vs 2.41 s per 74K prompt; and the judge sweep (94 conversations on one server) evicts finished conversations anyway, so write_back saves almost nothing. Not worth a check.
- EP rank imbalance (`rig/analysis/rank_imbalance.py` on recorded routing): the busiest of the 8 ranks carries on average 1.61x the mean routes in a 16K prefill chunk (p90 2.05x; kernel passes 1.57x), 1.68x at 768 tokens, 1.75x at 128 tokens (passes 1.29x). Every layer waits for its slowest rank, so MoE's critical path is ~1.3-1.6x a balanced one. Fixing it needs hot-expert replicas on other ranks (one replica slot costs 28.3 MB x 60 layers = 1.7 GB per rank; the memory rule leaves ~3.6 GB) plus cross-rank route assignment: judged too complex / untestable on one GPU for now.
- The wide-tile (wgmma) path of the expert kernel is MMA-bound: 32-row passes cost only +24% vs 64-row at 4096 tokens, so wider passes would save ~12% of prefill MoE at most.
- Scheduler CPU profile during prefill (`docker exec --privileged okc-serve py-spy record -p <container pid> ...`; py-spy from the host cannot resolve the containerized binary): the thread mostly blocks in the host-copy call while the GPU works; no large host-side stall at TP1 (GPU ~92-99% busy in prefill and decode windows).
