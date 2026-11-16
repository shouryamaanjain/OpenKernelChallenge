# Review: pipelined SP prefill (two halves, baton threads, NCCL-on-side-stream or CUDA-IPC pull)

Tree reviewed: `/home/ubuntu/okc-work/serving/wt-pl/python/sglang/srt/` against `snap-CE5`. All paths below are relative
to that `srt/` directory. Read-only review, Nov 16 2026; nothing was run.

Versions reviewed (the tree changed while I read it; this is the content I checked):
`layers/layernorm_sp.py` mtime 17:58:30 (includes `_PULL_MIN_RATE` / `usable`), `layers/layernorm_sp_pipeline.py`
17:54:29, `models/muse_spark.py` 17:54:00, `arg_groups/layernorm_sp_hook.py` and `arg_groups/fields/parallel.py`
17:54:00.

Marks: **[read]** = verified in the code; **[inferred]** = my reasoning about CUDA / PyTorch / NCCL semantics or
timing, not verified by running.

---

## 0. Findings, ranked

| # | Sev | Finding | Where |
|---|---|---|---|
| 1 | HIGH (silent corruption, pull only) | Pull copies write the caller's freshly allocated targets on the side stream with no wait on this rank's main stream | `layernorm_sp_pipeline.py:243-257` (`exchange`); targets from `layernorm_sp.py:287` (`addends`), `:561` (`incoming`), `sp_exit_gather` `output`, `muse_spark.py:1559-1568` (`gathered`/`taps`) |
| 2 | HIGH (crash or wrong logits / draft KV) | `_sp_state.gathered` leaks True when the logits processor does not reach the clearing branch: multimodal prefill (`input_ids=None`), autotune dummy run, exceptions. The next non-pipelined SP pass then skips both exit gathers and leaves `sp_active` True | `layernorm_sp.py:385, 504-506`; `logits_processor.py:559, 564`; `managers/mm_utils.py:885`; `muse_spark.py:1668-1692` |
| 3 | MEDIUM (silent corruption, config-dependent) | `forward_metadata` save/restore acts on the published backend object; with a `HybridAttnBackend` (prefill != decode backend) that is the base-class `None`, and FA3's real metadata is never swapped | `layernorm_sp.py:361-386`; `layers/attention/base_attn_backend.py:85`; `model_executor/model_runner_components/attention_backend_setup.py:218-244` |
| 4 | MEDIUM (OOM risk) [inferred] | `gathered` + `taps` (~1.6 GB at 16,384 rows, 5 taps) are allocated before the layer loop and held through it, on top of both parts' live transients; the unpipelined path allocates the gathered taps only after the loop | `muse_spark.py:1558-1568` |
| 5 | MEDIUM (wrong data, flag-dependent) | Routed-expert capture writes each part's ids from row 0 (`buffer[:batch, layer, :]`): part B overwrites part A's rows, rows past `M_B` keep stale ids. Hook does not refuse `--enable-return-routed-experts` | `muse_spark.py:1034-1042`; `state_capturer/base.py:48-50` |
| 6 | LOW-MED (validation) | `--layernorm-sp-pipeline-pull` without `--enable-layernorm-sp` passes the hook (early `return`) and `post_load_weights` still builds the transport (4 x capacity outboxes, IPC maps, timed exchanges) | `layernorm_sp_hook.py:23-40`; `muse_spark.py:2039-2051` |
| 7 | LOW (fragile invariant) | KV correctness for a cut sequence needs part B never to overtake part A inside a layer; this holds only because both parts issue the same number of exchanges per layer. Nothing asserts it | design; see section 3 |
| 8 | LOW (loud crash) | `pipelines_pass` checks `extend_seq_lens_cpu` only; `seq_lens_cpu`/`extend_prefix_lens_cpu` None crashes `_cut_sequence`; `filter_batch` raises on any unsupported non-None ForwardBatch field; `split_spec_info` assumes an Eagle-shaped `spec_info` | `layernorm_sp.py:339-353`; `layernorm_sp_pipeline.py:311-313`; `batch_overlap/two_batch_overlap.py:757-765, 870-877` |
| 9 | LOW | Cut exactly on a sequence boundary: `second.extend_start_loc` stays the parent's absolute offsets (not rebased); only the in-sequence cut recomputes it. Not read on the Muse/FA3 path today | `layernorm_sp_pipeline.py:299-300, 335-340`; `two_batch_overlap.py:727` |
| 10 | LOW (perf) | `torch.tensor(..., device=cuda)` H2D copies (non_blocking=False) in `split_extend_batch` / `_cut_sequence` synchronize the forward stream at every pipelined pass start | `layernorm_sp_pipeline.py:292-294, 324-332` |
| 11 | LOW | Outbox sizing comment is wrong and the size misses part 1's padded rows: o_proj g-bar partial is 2x capacity, the taps gather 1.25x, and part 1's expert partial exceeds capacity when `M - cut` pads past `ceil(rows/2)` (e.g. M=16,383 -> 8,200 rows). All fall back to NCCL deterministically, so perf only | `muse_spark.py:2047-2051` |
| 12 | LOW (hang on a rare error) | A worker thread that raises before `_run_part` (entering its `torch.cuda.device/stream/inference_mode` contexts) never calls `_finish`; part 0 then waits on its semaphore forever | `layernorm_sp_pipeline.py:106-113` |
| 13 | LOW (exotic configs) | Not refused: `--enable-deterministic-inference` with the NCCL pipeline (reduce-scatter becomes `all_reduce(input.clone())` on two side streams, possibly custom all-reduce without NCCL's per-communicator serialization); `--enable-pdmux` / any setup where consecutive passes run on different streams (breaks the slot-reuse chain of section 2b); multi-node TP with pull (CUDA IPC + /dev/shm) | hook |
| 14 | LOW | `usable == False` drops the transport and `empty_cache()` frees the outbox block while every peer keeps it mapped through the process-lifetime `IPCManager` (no reads follow, so harmless; memory may stay pinned by the peers' mappings) [inferred] | `layernorm_sp.py:251-255` |

Everything else I was asked to check came out correct; section 2 lists what I verified.

---

## 1. Findings in detail

### F1 (HIGH). Pull transport: side-stream copies are not ordered after this rank's main stream

**[read]** `PullTransport.exchange` (`layernorm_sp_pipeline.py:243-257`) does, on `side` (the part's exchange stream):
`side.wait_event(peer_event)` then `into(peer).copy_(peer outbox)`, for each peer. Nothing makes `side` wait for this
rank's own main stream. The targets are allocated by the caller on main immediately before the call:
`addends = partial.new_empty(...)` (`layernorm_sp.py:287`), `incoming = torch.empty_like(x)` (`:561`),
`output = hidden_states.new_empty(...)` in `sp_exit_gather` (`:323`), `gathered`/`taps` (`muse_spark.py:1559-1568`).
The NCCL path does this correctly: `_exchange` calls `side.wait_stream(main)` (`layernorm_sp.py:191`).

**Why it corrupts [inferred from caching-allocator semantics]:** a block freed on main is handed to the next main
allocation at once; that is safe only for work that also runs on main. Here the new tenant is written on `side`, which
can run before main has executed the old tenant's still-queued kernels. Large blocks are split and coalesced, so the
sizes need not match.

**What the side copy is actually ordered after:** the peer's event for exchange (p, n) is recorded on the peer after
the peer's main waited its arrival of (p, n-1). That arrival waited this rank's event (p, n-1). So the copy follows this
rank's main only up to its record of (p, n-1). It does **not** follow (a) the other part's stage that ran during the
hand-over at (p, n-1), nor (b) this part's own stage between (p, n-1) and (p, n).

**Concrete scenario:** rank r is the slowest rank in layer L (more routed rows, or a borrower in a lending pass), and
its host is a stage or more ahead of its GPU (normal in eager prefill). Part B's stage, enqueued during A's E5
hand-over, freed temporaries whose kernels are still queued (the `torch.cat` route payload, the projection output, the
`index_select` rows of a borrowed call, ...). Part A resumes and allocates `addends` (P x 4096 bf16 = 64 MiB at
P=8,192) for E6, which may land on or overlap that memory. The peers finish their experts first, so their E6 events
fire early. r's side stream then copies their rows into `addends` before r's main has run B's queued kernels. Result:
B reads overwritten inputs, or B's kernel later overwrites A's addends. Silent, timing-dependent, and per rank. Any
pull exchange can hit this, the qkv all-gather `output` and the all-to-all `incoming` included.

**Fix (no overlap cost):** order the copies after main at the moment of the call, before the hand-over:
```python
self._posted[self._rank][part][slot].record()
ready = torch.cuda.current_stream().record_event()   # targets were allocated before this point
...
with torch.cuda.stream(side):
    side.wait_event(ready)
    for step in range(1, world): ...
```
The peers' events sit at the same logical position, so this adds no serialization. Do **not** use
`side.wait_stream(main)` after the hand-over: by then main also holds the other part's stage, which would kill the
overlap. Waiting on the own IPC event `self._posted[self._rank][part][slot]` works too: no rank re-records it before
(p, n+2) (section 2b).

### F2 (HIGH). `_sp_state.gathered` is cleared only by one consumer path, so it leaks

**[read]** `run_pipelined` sets `_sp_state.gathered = True` in `finally` (`layernorm_sp.py:385`). The only reset is in
`maybe_exit_gather` (`:504-506`), which runs only when `input_ids is not None` and `runs_sp(...)` holds. Leak paths:

- **Multimodal prefill.** `MuseSparkForConditionalGeneration.forward` sends image/audio prefills through
  `general_mm_embed_routine`, which calls the language model with `input_ids=None` (`managers/mm_utils.py:885-888`).
  `pipelines_pass` reads `forward_batch.input_ids`, which is set, so a multimodal prefill of at least
  `--layernorm-sp-pipeline-min-tokens` rows pipelines. `MuseSparkTextForCausalLM.forward` then calls the logits
  processor with `input_ids=None` (`muse_spark.py:1692`), so `maybe_exit_gather` returns at its first check and
  `gathered` stays True. That pass's own output is correct. The judge's flags include `--mm-feature-transport cpu`
  (`RULES.md:77`), so multimodal requests are plausible.
- **Autotune dummy run.** `LogitsProcessor.forward` returns before `maybe_exit_gather` when
  `_autotune_run_lm_head is False` (`logits_processor.py:559-560`). Not reached with DFLASH on the judge's flags
  [read: `flashinfer_autotune.py` returns early for speculative runners], but latent.
- Any exception between the model forward and the logits processor.

**Consequence for the next SP pass that is not pipelined** (rows between `--layernorm-sp-min-tokens` and the pipeline
threshold, e.g. the shorter last chunk of a long prompt) **[read]:**
- `MuseSparkTextForCausalLM.forward` sees `pass_is_gathered()` True, so it neither packs nor gathers the taps. The
  sharded list `[S, 8192] x 5` goes to the logits processor.
- `maybe_exit_gather` takes the `gathered` branch: it clears the flag and returns the **sharded** `[S, h]` hidden
  states without setting `sp_active` False.
- The LM head prunes at `cumsum(extend_seq_lens) - 1` on S rows: out-of-range indices (device assert) or wrong rows.
- DFlash writes the draft KV from S-row taps for M positions.
- `sp_active` stays True into the DFlash draft, whose `fc` `ColumnParallelLinear` then takes the SP path.

**Fix (preferred, stateless):** drop the flag and test the shape. An SP shard has `ceil(M / tp)` rows, which never
equals `M` for `M >= min_tokens > tp`:
```python
# maybe_exit_gather, after the runs_sp check
if hidden_states.shape[0] == num_tokens:   # a pipelined pass returns its rows gathered
    get_forward().set("sp_active", False)
    return hidden_states, hidden_states_before_norm
```
Apply the same shape test in `MuseSparkTextForCausalLM.forward`: gather the taps only if they are still a list or have
fewer than `num_tokens` rows, and test `hidden_states.shape[0] != input_embeds.shape[0]` in the `input_ids is None`
branch.

**Minimal alternative:** reset `_sp_state.gathered = False` at the top of every `MuseSpark1xModel.forward`, clear it in
a `try/finally` around the logits call in `MuseSparkTextForCausalLM.forward`, and set `sp_active` False in the
`gathered` branch.

### F3 (MEDIUM). Metadata swap misses FA3 behind a wrapper backend

**[read]** `save_state`/`restore_state` read and assign `backend.forward_metadata` on `get_attn_backend()`
(`layernorm_sp.py:364-370`). `AttentionBackend` declares `forward_metadata: Optional[object] = None` as a class
attribute (`base_attn_backend.py:85`). `HybridAttnBackend` (built when the resolved prefill and decode backends differ,
`attention_backend_setup.py:218-244`) never sets it and delegates `init_forward_metadata` to the child
(`hybrid_attn_backend.py:144-146`). The swap then moves the wrapper's `None` around while
`prefill_backend.forward_metadata` holds whichever part ran `init_forward_metadata` last.

**Scenario:** with `--decode-attention-backend` set to something other than fa3, part B's init overwrites FA3's
metadata. Part A resumes and attends with B's `cu_seqlens_q/k`, `page_table` and `max_seq_len_q`, and writes its
sliding-window KV at B's `swa_out_cache_loc`. `KVWriteLoc` silently cuts a longer `swa_loc` to its prefix (b81
section 4d). Not triggered by the judge's flags (one backend, FA3), but nothing refuses it.

**Fix:** in `pipelines_pass` (or the hook) require `isinstance(get_attn_backend(), FlashAttentionBackend)`. Or swap the
metadata of `backend._select_backend(ForwardMode.EXTEND)` / every backend in `attn_backend_list`.

### F4 (MEDIUM, inferred). Peak memory

**[read]** At M=16,384 with 5 taps of 8,192 bf16: `taps` is 16,384 x 40,960 x 2 B = 1.34 GB and `gathered` 0.27 GB.
Both are allocated before either part starts (`muse_spark.py:1558-1568`) and live for the whole pass. Meanwhile both
parts hold their in-flight stage tensors. The unpipelined path holds only the 5 sharded taps (about 0.17 GB) during the
loop and allocates the 1.34 GB gathered taps after the loop's transients are gone.

Expected peak increase: up to about 1.6 GB on the largest prefill, at `--mem-fraction-static 0.85` [inferred; measure
with `torch.cuda.max_memory_allocated` on the rig].

**Fix:** allocate on first use, in `run_part` after `_forward_layers` returns (part 0 gets there one stage before
part 1 finishes, and only one part runs at a time, so there is no race).

### F5 (MEDIUM, flag-dependent). Routed-expert capture

**[read]** `_forward_experts` gathers the part's ids with `sp_exit_gather(topk_ids, num_tokens=sp_num_tokens())`; the
part's count is correct thanks to the save/restore. It then calls `capturer.capture(layer_id, topk_indices)`, which
writes `buffer[:batch]` from row 0 (`state_capturer/base.py:48-50`).

Part B therefore overwrites rows `[0, M_B)` with its ids, and rows `[M_B, M)` keep part A's tail ids, which belong to
the wrong tokens. Off on the judge [inferred].

**Fix:** refuse `--enable-return-routed-experts` together with `--layernorm-sp-pipeline-min-tokens`, or pass the
part's row offset to the capturer.

### F6 (LOW-MED). Hook gap for the pull flag

**[read]** In `handle_layernorm_sp`, the `if not cfg.enable_layernorm_sp:` block (`:23-40`) checks
`layernorm_sp_pipeline_min_tokens` but not `layernorm_sp_pipeline_pull`, then returns. The pull checks (`:57`) are
skipped. `post_load_weights` builds the transport on `layernorm_sp_pipeline_pull and world_size > 1` alone
(`muse_spark.py:2039-2042`), so pull without SP allocates 4 x 64 MiB per rank plus IPC mappings and the timed
exchanges for nothing.

**Fix:** refuse pull in the not-SP block, and gate `prepare_pull_transport` on `layernorm_sp_enabled()` and
`layernorm_sp_pipeline_min_tokens is not None`.

### F7 (LOW). Lockstep invariant

B's layer-L attention reads keys that A's layer-L KV write produced. The order only holds because A and B alternate
exchange by exchange and both issue the same exchanges per layer **[read]**:
- E1 qkv all-gather, E2 o_proj reduce-scatter or all-to-all, E3 routes, E5 expert input, E6 expert output, plus E4
  with routed-expert capture.
- Lending (`_sp_pass_lends`, threshold 5,120 on the part's P) moves E3 before the projection but keeps the count.
- Pull and NCCL exchanges each hand over exactly once.
- The router split (`ROUTER_GEMM_MAX_TOKENS = 8`) and every other row-dependent branch I found add no exchange.

Any future branch that adds an exchange only below a row threshold would hit part A (`P_A <= P_B` always) and let B run
ahead into stale KV.

**Fix:** a cheap guard. Count hand-overs per part and assert at the end that both parts made the same number, or keep
a per-part layer index and assert `layer_B <= layer_A` when B enters attention.

### F8-F14 (LOW)

- **F8 [read]:** add `seq_lens_cpu is not None and extend_prefix_lens_cpu is not None` to `pipelines_pass`.
  `filter_batch` raises on any non-None field it does not know (`two_batch_overlap.py:870-877`); I found none set on a
  text Muse EXTEND batch, but DFlash `spec_info` on an EXTEND batch would go through `split_spec_info`, which assumes
  `.draft_token` etc. Both are loud crashes on every rank: test them on the rig.
- **F9 [read]:** recompute `second.extend_start_loc` for the boundary cut as well, or always rebase it. `filter_batch`
  slices it without rebasing (`two_batch_overlap.py:727`). Not read by FA3, RadixAttention or the Muse layers [read by
  grep], so it is latent.
- **F10 [inferred from PyTorch copy semantics]:** `torch.tensor(..., device=cuda)` copies from pageable memory with
  `non_blocking=False`, which synchronizes the current stream. That is 5 syncs per pipelined pass start: the host waits
  out the queue, then the GPU idles while the host splits and enqueues the first stage. Build from host lists into
  pinned tensors with `non_blocking=True` (TBO does the latter, `two_batch_overlap.py:909-911`).
- **F11 [read]:** size the outbox as `ceil_align(ceil(rows/2), tp) + tp` rows of `hidden/2` bf16 and fix the comment
  ("the largest exchange of a layer" is the o_proj partial, which never fits).
- **F12 [read]:** wrap the whole of `on_thread` in the `try/finally` that calls `_finish`, or start the contexts
  inside `_run_part`. Consider `daemon=True`.
- **F13:** refuse `--enable-deterministic-inference` for the pipeline (not only for pull), `--enable-pdmux`, and
  `nnodes > 1` with pull. For pdmux-like stream changes, make the slot reuse independent of the stream: before writing
  slot s for (p, n), `current_stream().wait_event(self._last_arrived[p])`, the arrival of (p, n-1). It is a no-op in
  the normal case.
- **F14:** keep the failed transport referenced instead of freeing the outbox the peers still map. Or note in a
  comment that peers never read it again.

---

## 2. What I verified as correct

### 2a. Cross-stream / allocator (question 1)
- `_exchange` (NCCL path) **[read]**:
  - `side.wait_stream(main)` covers prior main-stream users of the input and output blocks.
  - `main.wait_event(arrived)` after the hand-over orders every later main use and the frees.
  - The callers' frames hold `output`/`shard`/`partial`/`incoming`/`x` across the hand-over, so the other part cannot
    be given those blocks.
  - GroupCoordinator's `all_gather_into_tensor` / `reduce_scatter_tensor` / `all_to_all_single` are in place and
    allocate nothing on `side` (`distributed/parallel_state.py:1116-1151, 1211-1215, 1363-1372`). The exception is
    deterministic mode, whose clone is allocated and freed on `side` (stream-safe; see F13).
- Pull path, other than F1 **[read]**:
  - Inside `with torch.cuda.stream(side)` only views are taken (`into(peer)` slices of contiguous tensors, `.reshape(-1)`
    and `.view(uint8)` of contiguous tensors); nothing is allocated there.
  - The payload is read into the outbox on main, in order after its producer.
  - The rank-local copies (`output[rank]`, `addends[rank]`, `chunks[rank]`) and `torch.sum` run on main after
    `main.wait_event(arrived)`.
  - `addends`/`incoming` are freed on main after their last main reader.
  - Events are created per call or are long-lived IPC events; no lifetime issue.
- The MoE router side stream, lending `pull`/`readback` streams and the expert-kernel scratch stay safe: every
  expert-kernel call, own and borrowed, is on main in issue order. `run_experts` contains no exchange.
  `_pull` waits main first, so B's copies into the shared lending scratch follow A's borrowed call (b81 X1-X3
  re-checked, `muse_spark_expert_lending.py:248-351`).

### 2b. Event / stream ordering of the pull transport (question 2)
- **The wait refers to this exchange's record. [read + CUDA semantics]**
  - Rank r issues `side.wait_event(E_q[p][s])` for exchange (p, n) only after `recorded[q][p] >= n`. Peer q publishes
    that after `record()` returned.
  - q can re-record `E_q[p][s]` only in exchange (p, n+2). q enters that only after its exchange (p, n+1) returned,
    and that required `recorded[r][p] >= n+1`.
  - r publishes n+1 only after its exchange (p, n), waits included, returned.
  - So no peer re-records the slot before r's wait call. 2 slots suffice.
- **No overwrite of a slot a peer is still copying from. [read, device chain]**
  - r writes slot s for (p, n+2) on main after `main.wait_event(arrived_r(p, n+1))`.
  - arrived_r(p, n+1) follows every peer's event (p, n+1).
  - Each peer recorded (p, n+1) on its main after `wait_event(arrived_q(p, n))`, and arrived_q(p, n) follows q's copy
    out of r's slot s.
  - This holds across passes and with NCCL exchanges interleaved. It assumes each rank uses one stream for a part's
    consecutive pull exchanges; see F13 for pdmux.
- **Load-time `_timed_exchanges` [read]:**
  - Every rank runs exactly 4 part-0 exchanges, with a CPU barrier before each and `torch.cuda.synchronize()` after,
    so all counters start the pipelined passes equal (part 0 at 4, part 1 at 0).
  - The device-wide sync also covers the default-stream to forward-stream change.
  - `usable` comes from `_min_over_ranks`, so it is the same on every rank.
- Rank-invariance of `_pulls` [read]: payload shapes (padded shards, routes `[S, 16]` int32) are equal on all ranks,
  so pull versus NCCL is chosen identically everywhere.

### 2c. Deadlocks (question 3)
- **Host [read + reasoning]:**
  - Every rank executes the same sequence of host steps.
  - A rank publishes its counter before handing over and spins only after the other part has published its own
    exchange.
  - Every device wait a rank enqueues targets work its peers enqueued at the same or an earlier step: IPC waits are
    issued only after the counter check, and NCCL collectives are issued at the same step everywhere. A host sync
    (lending H1 `read_counts`) at step i waits only on work from earlier steps, so by induction neither the spins nor
    H1 can cycle.
  - Two parts with different lending (e.g. M = 10,238 gives P_A 5,112 with no lending and P_B 5,128 with lending) keep
    the same exchange count; only E3 moves, so there is no hang.
- **Device [read + NCCL semantics, inferred]:**
  - NCCL kernels of one communicator are serialized in issue order across user streams (NCCL's per-comm device
    stream). A's and B's collectives on two side streams therefore cannot interleave differently on different ranks.
  - Pull copies use copy engines, not SMs.
  - No custom all-reduce or symmetric-memory kernel runs inside the SP region on the Marlin path [read: fused
    collectives off, `_reduce_and_unpool` gemm-AG paths skipped under SP].
- **Exceptions [read]:**
  - A failing part records `_failure`, and `_finish` wakes the other, which raises `_PartAbandoned` from `hand_over`.
    `hand_over` sits outside the `torch.cuda.stream(side)` blocks, so the stream context is restored.
  - `run()` joins, then re-raises.
  - Uncovered: F12. Also, a failure on one rank only leaves the peers in NCCL or a 300 s spin, as before.
  - A part that finishes early: `_finish` hands the baton on; later `hand_over` calls return at once.

### 2d. Semantics of the split (question 4) [read]
- **Batches:** `filter_batch` slices `input_ids`, `positions`, `out_cache_loc(_virtual)`, the per-sequence fields,
  `kv_loc_cols` (a `TokenSpan`, so the SWA write ids are the part's) and the part's
  `global_num_token_non_padded_cpu`. `_cut_sequence` then sets:
  - A's last sequence: `extend_seq_lens_cpu[-1] = left`, `seq_lens_cpu[-1] = prefix + left` (CPU tensor cloned first,
    so the parent and the eager registry buffers are untouched), device `seq_lens`, `seq_lens_sum`;
  - B's first sequence: `extend_seq_lens = rest`, `extend_prefix_lens = prefix + left` (cpu + device);
  - B's `extend_start_loc`;
  - both parts' `extend_num_tokens`.
- **FA3 EXTEND metadata** (`flashattention_backend.py:1181-1299`) reads exactly those fields:
  - B's first sequence gets `cache_seqlens = p + left + rest` and `q_len = rest`. Bottom-right causal alignment puts
    query i at key p + left + i, its true position.
  - A has `any(prefix)` False only when every prefix is 0, and then `cu_seqlens_q = cu_seqlens_k` is right.
  - The SWA page table is a gather of the full-to-SWA mapping, which the scheduler allocated before the forward.
- **Cases:**
  - cut inside the first sequence, inside a later one, on a boundary (`left == 0`, no cut; F9 aside), a cached prefix,
    `M % tp != 0` and `M % 2tp != 0`: all handled. `cut` is a multiple of tp, so only part 1 pads.
  - `cut >= tp > 0` because the hook enforces `min_tokens >= 2 * tp`.
  - Positions are the parent's `positions[start:end]` (1-D; Muse has no mrope).
- **Fields left at the whole-pass value** (`orig_seq_lens`, `capture_hidden_mode`, `return_logprob`, `kv_loc_plan`,
  ForwardContext's `moe_num_token_non_padded`) or set to None by `filter_batch` (`sampling_info`, `mm_inputs`,
  logits buffers): none is read in the Muse layer loop [read by grep]. RadixAttention's `padded_extend_real_tokens`
  sees the part's own count, so it does not trim.
- **KV order:** A's layer-L KV write is enqueued (A's stage between E1 and E2) before B's layer-L attention (B's stage
  between its E1 and E2, which starts after A hands over at E2). See F7 for the fragility.

### 2e. State between passes (question 5) [read]
- `_pipeline` is reset in `finally`.
- `forward_metadata` and `num_tokens` are restored in `finally`. `num_tokens` goes back to the previous pass's stale
  value, which nothing reads once `sp_active` is False.
- `sp_active` is set False in `finally`.
- The ContextVar forward batch: part 0's `with set_forward_batch` resets on exit, part 1 runs in its own
  `copy_context()` copy.
- `forward_context._current` is a module global shared by both threads, as intended.
- Thread-local torch state: device, stream, grad and inference mode are re-entered in the worker. Autocast is unused on
  this path. The worker thread dies after each pass, and cuBLAS handles go back to PyTorch's pool [inferred].
- `pipelines_pass` refuses capture and compile.
- **Not fine:** `gathered` (F2).

### 2f. Output contract (question 6) [read]
- `MuseSpark1xModel.forward` returns `(hidden [M, h] operator dtype, taps [M, 5h] operator dtype)` when
  `layers_to_capture` is set, else `hidden`.
- Each part's shards gather end to end into rows `[start, start + tp * S_part)`, i.e. token order, and the part-1
  padding rows are sliced off.
- The packed taps tensor is the same object type as on the unpipelined SP path (`pack_aux_hidden_states` passes
  tensors through). `_check_aux_hidden_states` (5 = 40,960 / 8,192), FULL capture, LAST capture and input-logprob
  slicing all accept a tensor.
- Muse never produces `hidden_states_before_norm`.
- The non-pipelined return condition changed from `if aux_hidden_states` to `if self.layers_to_capture`: equivalent,
  because ids are range-checked in `set_dflash_layers_to_capture`.
- Nit: a duplicated layer id would make the pipelined `taps` width `len(list) * h` while the captures are per unique
  layer, giving a shape error on the pipelined path only.

### 2g. Differences from two ordinary consecutive SP passes (question 7)
- **Pull reduce-scatter numerics [read]:** `torch.sum(addends, dim=0)` (fp32 accumulate, one rounding, rank order) is
  not NCCL's ring order, so results are not bitwise equal to the NCCL path. The hook already refuses pull with
  deterministic inference.
- **Per-part decisions [read]:** lending (5,120 on each part's P) and expert-kernel launch shapes follow the part's
  rows, as two consecutive passes would.
- **Routed-expert capture:** F5.
- Otherwise identical in data flow: both read the fp8 paged KV of the cut sequence, and the logits run once on the
  whole batch.

### 2h. Deletions [read]
- No dangling references: grep over all of `wt-pl` (excluding .git) finds no `pull_gather`, `PulledGather`,
  `_release_outboxes`, `expert_replicas`, `layernorm_sp_expert_replicas` or `_chained_all_reduce`.
- The expert kernel's `replica_table` defaults to `None`, and `scratch.no_replicas` and
  `pack_muse_spark_nvfp4_experts(spare_rows=0)` are the old flag-off behaviour. So configs without the removed flags
  run the same kernel calls.
- `_all_gather_into` / `_reduce_scatter_into` / `_all_to_all_matmul_into` with `_pipeline is None` reduce to the old
  collective. `_release_outboxes()` was a no-op without the flag.
- `warm_up_collectives` lost only the decode-size chained all-reduce timing log, a startup-only change.
- Launches that still pass `--layernorm-sp-pull-gather` or `--layernorm-sp-expert-replicas` will now fail to parse.

---

## 3. (a) What a rig test must cover before a multi-GPU node (most valuable first)

1. **Leak repro (F2):** a multimodal (image) request whose prefill is at least the pipeline threshold, then a text
   request whose SP pass is non-pipelined (`--layernorm-sp-min-tokens` <= rows < pipeline threshold). Expect a crash
   or wrong output before the fix. Also run text pipelined then text non-pipelined, then decode/verify. Check
   `sp_active` and `gathered` after each forward.
2. **A/B equality, pipeline with NCCL vs off**, real-weights rig, DFlash on: compare logprobs, the final hidden rows
   and the taps the draft receives (tolerance), and DFlash acceptance. Batches:
   - (i) one 16,384-row chunk, cut inside the sequence, no prefix;
   - (ii) the same with a cached prefix (radix hit, HiCache on, as on the judge);
   - (iii) several sequences, cut exactly on a boundary;
   - (iv) cut inside a later sequence;
   - (v) M odd and M % 16 != 0 (e.g. 16,383, 12,345);
   - (vi) M = 10,238 (one part lends, the other does not);
   - (vii) a long prompt across 3+ chunks, so pipelined and non-pipelined passes alternate.
3. **A/B pipeline-pull vs pipeline-NCCL, with a timing stressor for F1:** make one rank slow (`torch.cuda._sleep` on
   main before each pull exchange, or a heavier routing skew) and repeat each prompt several times. Nondeterministic
   or diverging outputs on that rank mean an ordering race. Run before and after the fix.
4. **Peak memory (F4):** the largest pass (16,384 rows, DFLASH taps) at `--mem-fraction-static 0.85`, pipeline on vs
   off. Record `max_memory_allocated` and check for OOM. Include load-time memory with pull (4 x 64 MiB outboxes plus
   the timed-exchange buffers) before KV pool sizing.
5. **Slot cycling and mixed transports:** at least 3 consecutive pipelined passes, so each (part, slot) is reused
   across passes. Include M = 16,383, where part 1's E6 exceeds capacity and goes NCCL while part 0 pulls, and
   `--layernorm-sp-replicate-o-proj` on and off (the all-to-all pull path).
6. **Failure paths:** inject an exception in part 1 on all ranks (expect a clean raise, no hang), and on one rank only
   (expect a 300 s RuntimeError from the pull spin on the others; record what NCCL-only does).
7. **Config refusals:** a split prefill/decode attention backend (F3), `--enable-return-routed-experts` (F5), pull
   without SP (F6), deterministic inference, pdmux.
8. **Overlap actually happens:** nsys on the twin. A's collective or pull copies should sit under B's stage, the
   hand-over count per pass should be about 62 x 5 x 2, and the H1 (`read_counts`) host stalls should be visible: they
   now also wait for the other part's queued stage.

## 4. (b) What a maintainer would object to

- **Module-global mutable coupling:** `_sp_state.gathered` (set by the model, cleared by the logits processor) is the
  source of F2. `_pipeline` and `_pull_transport` globals: "prefer stateless". Use the shape test, and keep the
  pipeline in a context object passed down or scoped by a context manager.
- **Duplication:** `_cut_sequence` re-implements `derive_fields_related_to_seq_len_for_two_chunk`
  (`two_batch_overlap.py:602-663`) with a different split point. Generalize upstream's helper with a
  `left_tokens` / split-index argument instead.
- **One OS thread per forward** plus a busy spin that holds the GIL with no yield (`layernorm_sp_pipeline.py:237`):
  expect objections. Use a persistent worker created and warmed at load, and `time.sleep(0)` or a bounded backoff in
  the spin. A raw `/dev/shm` temp file for counters will also draw comments (unlinked after the barrier, which is
  good). The c10d store or `multiprocessing.shared_memory` is the familiar choice.
- **Init-static values:** `pipelines_pass` re-reads `get_parallel().layernorm_sp_pipeline_min_tokens` and
  `tp_group.world_size` on every SP pass. Put them in `_SPModelConfig` via `configure_sp`, like `min_tokens`.
- **Keyword arguments:** `layernorm_sp.sp_gather_into(gathered[rows], shard)` and
  `_eager_all_gather_into(output, shard.contiguous())` (2 args), and `compute_position(prefill_backend, ...)` (4 args,
  copied) are positional.
- **Typing:** `run_pipelined(parts: list) -> list` should be `list[Callable[[], None]]`. `split_extend_batch` returns a
  bare `list` and its `batch` is untyped.
- **Comments:**
  - The `_SLOTS` comment ("passes with its copy out of the first long done") states timing where the guarantee is a
    device-order chain; write the invariant (section 2b).
  - The `post_load_weights` capacity comment is factually wrong (F11).
  - `_SPForwardState.gathered`'s comment describes the leaky protocol.
  - Multi-line docstrings on private helpers (`_exchange`, `_timed_exchanges`, `_pulls`) go against "internal helpers
    get nothing / one line".
- **Validation lives in two places:** the hook (`min_tokens >= 2 * tp`, Marlin, no unified memory or DP attention)
  and `pipelines_pass` (translating KV, capture, compile). The cases that should be refused (F3, F5, F6, F13) belong
  in the hook.
- **Lazy imports inside functions** (`TboForwardBatchPreparer`, `compute_position`, `attention_backends`,
  `cuda_vmm_utils`): fine if they avoid an import cycle. Otherwise reviewers ask for top-level imports.
- **Style rules followed:** no new `dataclass`, no new defensive `getattr`/`hasattr`. The pre-existing
  `getattr(get_forward(), "sp_active", False)` calls in `muse_spark.py` are not new.
