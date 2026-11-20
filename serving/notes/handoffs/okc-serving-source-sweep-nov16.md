---
name: okc-serving-source-sweep-nov16
description: "Nov 16 sweep of the AGENTS.md sources for compute multipliers - what each source offers, which are already in the tree or closed and why, the corrected time map of a judge prefill layer, and the one new candidate (pulled qkv gather, tree CE5)"
metadata:
  node_type: memory
  type: project
  originSessionId: b4eabac4-3a0e-4bb8-aefa-10559eea4986
  modified: 2026-11-16T14:17:39.910Z
---

Done 2026-11-16 at the user's request (fetch the AGENTS.md sources, collect multipliers across disciplines, judge with the twin: [[feedback-bold-goal-and-local-simulation]]). Full table: `rig/RESEARCH_LOG.md`, entry "Nov 16 13:55-14:10 - source sweep". Do not redo the sweep; read that entry.

**How to fetch.** No direct page fetch tool in this harness: `web-fetch` agents (model opus) read pages; WebSearch is direct. LMSYS's blog index is a JS page (use WebSearch with `allowed_domains: ["lmsys.org"]`). NVIDIA forums return 429 to the fetcher. PDFs: `uv run --with pypdf python -I script.py` (no poppler on the box).

**Verdicts (source finding -> state here).**
- Hazy TP megakernel "distributed transpose" / replicated o_proj -> our `layernorm-sp-replicate-o-proj`.
- TensorRT-LLM ISER-MoE (x0.81 expert kernel) -> lending (x0.80-0.82), at the published state of the art.
- TensorRT-LLM DWDP, MoE-Prefill / AsyncEP (arXiv 2605.02960, 1.3-1.5x on 8xH100/H200 in vLLM): each GPU runs whole requests and gathers the next layer's expert WEIGHTS over NVLink; = rank-local prefill, closed here (attention weights are TP-sharded: +24 GB per GPU or a per-layer weight gather; 25-45 KB of patch against ~11 KB left).
- sgl-muse-mega (GB300, batch 1, 12.9 -> 5.9 ms per step): experts tensor-parallel inside the kernel, sentinel polling between GPUs, 200-320 KB of kernel per layer variant, Blackwell instructions: not portable in the budget.
- Colfax: pipelining alone = 65% of tensor peak, CUTLASS best 84%. Our mean rank's expert kernel is at ~80% of the clock-capped floor inside the server (2.94 ms vs 2.36 per 16K chunk); the loss is balance (slowest / mean 1.54, 1.23 after lending).
- DFlash paper / DFlash 2: nothing to add losslessly (selector is in the model; longer blocks and trees closed by judge / replay numbers).
- SwiftEP (NSDI 26): copy engine has high per-call CPU-GPU sync latency (bad for many small transfers), register load/store reaches ~50% of the link; TMA from ~15 SMs saturates it. Hazy: copy engine 81% of the link on B200 for large contiguous copies, needs ~256 MB chunks on 2xH100 to peak.

**Corrected time map of a judge prefill layer-chunk (patch-M, 10.34 ms).** The twin timed a chunk with 0-16K of context. Full-attention layers (16 of 62) over the 74K prompt's later chunks add ~0.95 ms per layer-chunk (FA3 at ~550 TFLOPS: ~11% of first-turn prefill, no lever). Compute path ~7.65 ms, collectives 1.6-2.0 at 350 GB/s, unexplained 0.7-1.1.

**New candidate: pulled qkv gather** (`--layernorm-sp-pull-gather`, tree `wt-ce`, `snap-CE5`, `patch-CE5.diff` 983726a2e89344d4, 395,277 B; the flag takes the copies in flight: `--layernorm-sp-pull-gather N`, 1 to tp_size - 1). Each rank's shard goes to an outbox the peers mapped over CUDA IPC at load; a one-element NCCL all-gather is the fence; the peers' shards are copied in on a side stream (copy engine, no SMs) one rank at a time while the qkv GEMM of each arrived block runs. Hypothesis -3.5..-6.5% chunk time, score +2..+3.5%, chance ~35% (the failed NCCL pipelining, patch-P, lost because NCCL kernels took SMs). Its load-time log line ("SP g of N rows per rank: all-gathered A ms; pulled with 1 / 2 / 7 copies in flight B / C / D ms") measures both forms on the judge in any run carrying the flag. Rig: RIG_PULL_BREAK / RIG_LOG_PULL, `tests/chain/chain_pull.sh`, queue `tests/chain/queue_nov16m.sh` (full validation of CE5).

**Trap found.** compute-sanitizer times out attaching ("No attachable process found") when the test waits on the GPU lock, then the target hangs holding the lock and the wrapper script reports 0 invalid lines: run memcheck with `--launch-timeout 3600` and check that the cases actually printed.

Related: [[okc-serving-work-state]], [[okc-serving-judge-twin]], [[okc-serving-sp-pipelining-facts]], [[okc-serving-expert-lending]].

**Nov 16 14:55 additions.** The judge's `result.startup_log` is truncated to the first ~8 KB and the last ~24 KB before the first request (all 20 saved runs): anything a patch logs while the weights load is elided. CE5 therefore gathers each load-time measurement's minimum over the ranks and has rank 0 log the lines again at the first verify forward (traced at the end of startup). Pull-everything (expert input / output, o_proj exchange as pulls) is closed: <= 0.25 ms per layer for 7-12 KB (research/b79/pull_all.md); a spin-wait kernel cannot run beside the expert kernel (it fills an SM's registers). The user runs seven deep-research prompts; reports are to land in `research/deep/`.

**Nov 16 16:40: the user's seven deep-research reports (`research/deep/1..7`) read in full; digest and a lead-by-lead check in `rig/RESEARCH_LOG.md` (entries 16:20-16:40). Do not reread them.** Net: nothing above ~3% that fits the rules. Leads and what the checks said: register-sourced weights and one wgmma group in flight are already in our kernel (`wg_wait<1>`); the copy-engine gather is the top recommendation of five reports and is the pulled gather in CE5 (H200 evidence: 74% of a peer transfer hidden beside GEMMs, 376 GB/s per flow with eight 64 MiB flows; twin: block GEMMs are free and `rig/tests/block_gemm_bits.py` shows them bit-identical to one F.linear); request-local lookup inside the block of 8 was already measured on Nov 12 (replay, real drafter: +2.9% tokens per step, the drafter already accepts 5.09 of 7 where a long match exists); 6-bit recoding of the FP8 block scales is valid on the real checkpoint (56 distinct bytes, `rig/analysis/scale_alphabet.py`: -2.8% decode weight stream, -1.5 GB per GPU) but parked; decode collectives are already on the H200-tuned one-shot custom all-reduce (1-3 us per site left); long-context attention measured by the twin at 1.25 ms per layer-chunk (615 TFLOPS: no lever); the 16-m-tile stage measured x0.924. Open at 16:40: the pull flag's real-like pair differs on its first eager 1,300-row forward (queue o decides noise vs defect).
