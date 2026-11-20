# Audit: `--speculative-num-draft-tokens 12 / 16` on the frozen tree (read-only, Nov 20 00:10-00:20 UTC)

Tree: `research/b125/q31/tree-cand31/python/sglang` (PL9q31; PL9q30 differs only in the lookup consensus branch,
not block-dependent). Paths below are relative to that `python/sglang`. Checkpoint
`/opt/dlami/nvme/okc/dflash2/config.json`: `block_size 8`, `conv_kernel_size 2`, `conv_group_size 16`,
`selector_rank 256`, `selector_top_k 16`, `is_causal false`, vocab 202048.

## BLOCKERS / costs (nothing crashes; one large fast path is lost)

**B1. Our fused verify attention is OFF at 12 and 16. Falls back to the stock chain (correct, slower).**
- `kernels/ops/attention/muse_spark_verify_attention.py:24` `BLOCK_TOKENS = 8` ("Fixed by the kernels: tokens per
  request"); `_PARTIAL_VALUES = 128 * 68` = 8 tokens x 8 q-heads/kv-head x 2 kv-heads: the kernels are q_len-8 only.
- Guard `srt/models/muse_spark.py:436-440`:
  `isinstance(backend, FlashAttentionBackend) and backend.fa_impl_ver == 3 and backend.topk <= 1 and
  backend.speculative_num_draft_tokens == verify_attention.BLOCK_TOKENS and ...` -> returns None, and again
  `muse_spark.py:468-469` `qkv.shape[0] == verify_attention.BLOCK_TOKENS * num_requests`.
  `backend.speculative_num_draft_tokens` is the resolved verify width (`layers/attention/flashattention_backend.py:224-237`) = 16.
- The only call site is behind that guard (`muse_spark.py:549-557`); no other caller of the op in the tree.
- Fallback = `muse_spark.py:558-584`: split qkv -> `FusedQKNorm` Triton (+RoPE on sliding layers) -> `_fused_kv_store`
  returns None for FA3 (it requires `TRTLLMHAAttnBackend`, `muse_spark.py:512-514`) so `self.attn(..., save_kv_cache=True)`
  -> stock FA3 target-verify (flashattention_backend.py is byte-identical to the stock base) -> `_fused_o_norm_gate`.
  This is the chain the kernel was built to reproduce bit-for-bit, so outputs stay exact; no wrong-result risk.
- Cost (RESEARCH_LOG Nov 14 11:16 go/no-go, at 8 rows): stock chain vs our kernel per layer: sliding 25 -> 8.9 us
  (B1-4), 36.5 -> 17.3 (B32); full 38.9 -> 19.4 (B1), 71.2 -> 47.8 (B4), 402 -> 247 (B32). Summed: ~1.1 / 1.1 / 3.4 ms
  per verify step at 1 / 4 / 32 users are given back (plus FA3 at 16 q rows is somewhat slower than at 8). At ~12.5 ms
  per 1-user cycle that is ~9% per step before any other growth. The measured acceptance gain must beat this.

**B2. Drafter runs out of training distribution, including slots 1-7.** `is_causal: false` -> drafter layers are
`ENCODER_ONLY` (`srt/models/dflash.py:163-169, 172-196`): every block position attends to every other, so at 16 the
first 7 drafted slots also see 8 extra mask tokens and RoPE distances up to 15 never seen in training (trained block 8).
Proposals for slots 1-7 CHANGE, not only 8-15 are added. The 2-tap conv (`dflash.py:526-539`) only looks back 1
position, so it is not the issue. Lossless (verify decides), but acceptance per slot may drop: measure, do not assume.

**B3. Smaller paths lost at low loads (all stock code or already used at other loads; exact):**
- NVFP4 experts kernel variant (`kernels/ops/moe/muse_spark_nvfp4_experts.py:108-116`): 1 user 8 rows `rows8`
  (A-path, early arrive) -> 16 rows `rows32` (multi-pass); 4 users 32 rows `rows32` -> 64 rows `full`. 12: 12 -> rows32, 48 -> full.
  Also 2x rows routed: more distinct experts per rank per step (the main decode cost; measured separately).
- Router (`muse_spark.py:222-225`, stock): 1 user 8 rows -> fp32 `F.linear`; 16 rows -> split-bf16 router (`forward_split2`).
- `prepare_early` (`muse_spark.py:938-944`, stock, `<= 128` rows): kept at 1 / 4 users, lost for bs 9-16 (16-user load).
- Unpooler deferred gather (SM90 cap 64 rows, `kernels/ops/communication/muse_spark_all_gather.py:37,53-61`): bs<=4 at
  16 (64 rows, inclusive) still fused; bs 5-8 drop to replicated GEMM (today bs<=8). 32 users: replicated in both.

## Fine at 12 / 16 (one line each)

1. Flag plumbing: `srt/arg_groups/speculative_hook.py:368-387` only checks equality with `--speculative-dflash-block-size`
   (unset); `389-425` infers only when unset; worker `srt/speculative/dflash_worker_v2.py:543-560` accepts the override,
   logs WARNING "DFLASH block size mismatch ... draft config block_size=8", calls `set_block_size(16)`. No clamp, no
   power-of-two assert anywhere (grep); 12 is accepted (`_grouped_conv` uses `%` for non-pow2, `dflash.py:531-534`).
2. Drafter tables: no table indexed by block position. `set_block_size` (`dflash.py:833-844`) updates both convs;
   conv weights are [2, taps, hidden] (taps=2), selector codebooks are [vocab, 256] (`dflash.py:1196-1219`);
   `_score_edges`/`_follow_maps`/walk use `scores.shape[1]`. Sampler buffers all sized `max_bs * (block_size-1)`
   (`dflash_worker_v2.py:147-177, 259-277`: `out`, `uniforms`, `candidate_out`, `q_out`); Triton walk
   `slots` constexpr (`kernels/ops/speculative/dflash.py:252-294`). Prepare/accept kernels mask `cols < block_size`
   with `BLOCK_SIZE = next_power_of_2(block)` (`dflash.py:9-64, 120, 146-196, 226, 394`). No OOB.
3. CUDA graphs: width = `decode_num_tokens_per_req` = block (`model_executor/runner/decode_cuda_graph_runner.py:359-361`);
   `get_batch_sizes_to_capture` (`runner/base_cuda_graph_runner.py:71-117`) has no token cap, only bs <= pool size and
   alignment; `max_num_token = max_bs * width` = 512 (`decode_cuda_graph_runner.py:424-429`); FA3 graph state sized
   `max_bs * speculative_num_draft_tokens` (stock, `flashattention_backend.py:2538-2673`). Replay check `862-869` consistent.
4. Pooler slice + all-gather (n=4096): `1 <= m <= 512` and `m*n*2 <= max_push_size` (`muse_spark_all_gather.py:79-89`);
   capacity reserved as 512*4096*2 = 4 MiB (`srt/layers/communication/muse_spark_gemm_ag.py:28-49`, called at
   `muse_spark.py:691-699`). 32 x 16 = 512 rows: on the fast path, exactly at the inclusive bound (12: 384).
   Note: any future bs > 32 at 16 would silently drop to the replicated GEMM.
5. Fused all-gather + norm (unpooler boundary): `m*cluster <= num_push_blocks` = 8x16, 16x8, 32x4, 64x2 = 128 <= 132
   (`muse_spark_all_gather_norm_residual.py:64-91`, `layernorm/muse_spark_norm_residual_jit.py:52-66`). OK.
6. Experts kernel: verify <= 1,024 tokens per launch (`muse_spark_nvfp4_experts.py:29, 64, 324`): 512 stays on the
   token-launch path with replicas; route rows only above 1,024 (prefill). Scratch is static (sized for 1,024 tokens /
   20,480 rows), no growth.
7. Replica plan: `step_rows = speculative_num_draft_tokens` (`layers/muse_spark/muse_spark_expert_replicas.py:180-185`);
   simulated batch sizes 1..64 requests (64 x 16 = 1,024 <= MAX_REPLICA_TOKENS, `57-74`). Self-consistent.
8. Expert lending, pipeline pull, layernorm_sp: EXTEND only (`layers/layernorm_sp.py:111-125`; lending also needs
   `num_rows >= 5120` and not capturing, `muse_spark.py:1092-1098`). Unaffected.
9. Finalize-AR fusion: Blackwell only (`muse_spark.py:1452-1458`, capability 10). Not on the judge.
10. rms_norm_torch_order `_MAX_ROWS = 1536` (`kernels/ops/layernorm/muse_spark_rms_norm.py:31`); routing JIT
    `_LARGE_BATCH_TOKENS = 2048` (`kernels/ops/moe/muse_spark_routing_jit.py:31`); fc split gatherer
    `min(max(32*16, 49152), 8192)` = 8192 rows (`dflash.py:796`, `distributed/device_communicators/triton_symm_mem_ag.py:427-446`). All unchanged paths.
11. Lookup (`kernels/ops/speculative/dflash.py:405-646`): SLOTS = `out.shape[1]` = 15 (11 at 12), COLS =
    next_pow2 = 16; all loads/stores masked `j < SLOTS`; `_chain` reads `ring + (pos & (W-1))` (always in the row);
    `_walk_confidence` static_range(SLOTS), STEPS = min(slots, 3); match depth tile 16 and N_MIN 12 are not tied to the
    block. `lookup_store_block = 1 << (block-1).bit_length()` = 16 for both 12 and 16 (`dflash_worker_v2.py:810`),
    covers `count <= block` in `store_lookup`; `stride = out_tokens.stride(0)`. History [rows, 131072] independent of
    block. Only tuning (gates were chosen for 7 slots) may be off; lossless.
12. Accept / commit: stock. Commit lens <= block; output processor appends the run then `update_finish_state` caps at
    max_new_tokens (`managers/schedule_batch.py:1995-2046`), so the client gets exactly max_new_tokens; overshoot is
    only wasted compute (up to 15 rows). Acceptance histogram grows on demand (`schedule_batch.py:1566-1572`). KV:
    verify slots = `bs * block` per step, `req_to_token` writes via `prepare_dflash_draft_block` / `end_offset =
    prefix_lens + block_size` (`dflash_worker_v2.py:2636-2703`), row headroom `4 + num_draft_tokens`
    (`mem_cache/allocation_sizing.py:105`). No constant 8 in our code paths (grep of the patch's added lines).
13. Hang risk: block size is uniform across ranks; no new rank-dependent branch. Collective counts unchanged per step.

## Memory (estimate, per rank, bs 32)
- Post-capture KV sizing and graph-pool borrowing are OFF by default (`srt/environ.py:640, 1661`), so graph pools sit
  outside mem-fraction-static and add to the peak.
- Shared verify logits buffer rows = `max_decode_logits_rows` = 512 (`model_executor/model_runner.py:905-929`):
  [512, 202048] fp32 = 414 MB vs 207 MB today: **+207 MB** (plus any gather temporary of the same size in the pool).
- Graph-pool activations at 512 tokens vs 256 (hidden 8 MiB/tensor, aux hidden 5 x 8192 x 512 bf16 = 42 MB, draft
  candidate logits [480, 25256] fp32 = 48 MB): roughly **+0.1-0.3 GB**.
- Sampling verify rehearsal (`dflash_worker_v2.py:888-990`): [32 x 16, vocab] fp32 = 414 MB input + measured peak;
  only touched if requests sample; transient in the caching allocator, about **+0.4-0.8 GB** over today at its peak.
- Total: about +0.3-0.6 GB (greedy) to ~+1.2 GB (sampling) per rank. Recent judge readings were -6.6..-7.9 GB vs the
  +2 GB limit (memory file okc-serving-pipelined-sp), so not a blocker, but count it.
- 12: about 3/4 of the above deltas.

## Could not determine by reading
- Acceptance length at 12/16 for this checkpoint (B2): the separate real-weights measurement decides.
- Exact FA3 time at 16 q rows on the H200 (only the 8-row stock-vs-kernel numbers exist).
- Whether the shared graph memory pool is dominated by the prefill graphs (`cuda-graph-max-bs-prefill=2048`), which
  would absorb the decode delta; the memory numbers above are upper bounds.
- Judge sampling parameters (greedy vs sampled) -> whether the lookup (greedy only) and the sampling-verify memory apply.
