# Batch 78 job A: independent review of the pulled qkv gather (`--layernorm-sp-pull-gather N`, snap-CE2)

**Tree reviewed:** snap-CE2 (`patch-CE2.diff` 7df3480f7a93d9a9, 389,831 B), identical to wt-ce. CE2 against snap-X14
differs in five files:
- `layers/layernorm_sp.py`: +178, including the timed collective warm-up;
- `arg_groups/layernorm_sp_hook.py`: +22;
- `arg_groups/fields/parallel.py`: +9;
- `arg_groups/field_order.py`: +1;
- `models/muse_spark.py`: +19.

**Labels:** R = read (file:line in snap-CE2; `sp.py` = `python/sglang/srt/layers/layernorm_sp.py`); M = measured
earlier (named); P = published (in `copy_engine.md`); E = inference.

## Bottom line

**I found no correctness bug in CE2, including with several copies in flight.** I tried to break the ordering in
every sequence the server can run (section V1) and could not.

**What would stop me shipping the flag in a judge check:**
1. **A value other than 1.** `--flag layernorm-sp-pull-gather=1` is the one to check.
   - The flag is an int now: a bare `--layernorm-sp-pull-gather` is a CLI error, and that crashes the server.
   - Above 1 is unlikely to help and may hurt (finding 2): the published evidence says peer copies into one GPU go
     through one pipe, and everyone-pulls-from-everyone runs at 193-277 GB/s per GPU on HGX H100 against ~350 for
     disjoint pairs.
   - More copies in flight also delay the first peer block and so the first overlapped GEMM.
2. **The load-time line showing the pulled form (1 in flight) no faster than the all-gathered form.**
   - It is measured at the largest shard with all 8 ranks running, which is the honest comparison.
   - But it does not cover the small SP sizes (finding 3), and a millisecond-long idle measurement may not show the
     power-cap clock loss under sustained load (finding 2).
3. **Nothing correctness-related blocks a check.** The one latent hazard (finding 1) is structural today. The load-time
   timing loop is the only place where it is not, and there it is harmless because every shard written is zeros.

## Findings, ranked

### 1. MEDIUM (latent correctness): the outbox rewrite is fenced only by "some later TP collective"; nothing enforces it

**How each direction is ordered (R):**
- **Writes before reads:** the 1-element all-gather (`sp.py:378`), on every rank.
- **Reads of use k before the writer's rewrite in use k+1:** only the next TP collective on the readers' main streams,
  after their last `main.wait_event` (`sp.py:395-398`).
- In Muse that collective always comes within the same layer:
  - the o_proj reduce-scatter (`linear.py:1774` -> `sp.py:600` -> `:218`);
  - or the replicated o_proj's all-to-all (`muse_spark.py:592-593` -> `sp.py:516` -> `:489`).

**Where it is not guaranteed:**
- `_pulls_gather` (`sp.py:402-414`) accepts any SP `ColumnParallelLinear` participant whose input fits the outbox
  (`linear.py:619-620`), not only qkv.
- Any future second pulled gather before a collective, or any mode that interleaves two forwards' layers on two
  streams, would race. The rig, with every rank on one GPU, would not see it.
- **The load-time loop already does it:** `prepare_pulled_gather` now runs the pulled form six times
  (1 / 2 / 7 in flight, twice each, `sp.py:346-352`) with only a local `torch.cuda.synchronize()` between calls.
  Rank r can rewrite its outbox while a slower peer still reads r's previous call. It is benign only because `shard`
  is `new_zeros` (`sp.py:338`).

**Fix:**
- Add `torch.distributed.barrier(group=tp_group.cpu_group)` after each `torch.cuda.synchronize()` in the timing loop
  (`sp.py:349`, `:352`).
- In the forward, a rank-symmetric guard. A module flag cleared at the end of `_pulled_gather_matmul` and set in
  `_reduce_scatter_into`, `_all_gather_into` and `_all_to_all_matmul_into` (`sp.py:170-176`, `:478-493`). While the
  flag is cleared, `_pulls_gather` returns False, which falls back to the NCCL all-gather (safe).
- At least, state the invariant at `sp.py:375-377`:
  - "every use must be followed by a TP collective before the next use: the o_proj reduce-scatter or all-to-all";
  - "before its next collective completes" in place of "before the forward's next collective".

### 2. MEDIUM (performance, decides the value): copies in flight, copy engine against SMs, HBM / power interference

**More than one copy in flight (P + E; `copy_engine.md`):**
- Peer copies into one GPU share one ingress. NVIDIA's forum: 7 IPC peer copies on 7 streams into rank 0 serialized,
  with "there is only one pipe/connection to that GPU".
- The driver assigns copy engines by direction, so one engine does all peer copies.
- A single 32 MiB copy already reaches ~355 GB/s, 79% of the link (ParallelKittens, HGX H100).
- So `in_flight = 2 / 7` can at best gain the last ~10%. With every rank pulling from every peer at once, HGX H100
  measured 193-277 GB/s per GPU against ~350 for disjoint pairs (busGrind, HGX H100). Running out of lockstep only
  makes that worse.
- Also, with k in flight, the first peer block lands after about k copy-times instead of one. So the first overlapped
  GEMM starts later.
- **Use 1.** The staggered order (`sp.py:386-387`) is the right one: every step is a permutation, one sender per
  receiver. PyTorch's fused all-gather-matmul pulls the same way.

**Copy engine or SM kernel (R + P):**
- The peers' outboxes are wrapped as local-device tensors (`tensor_from_pointer(..., device_id=outbox.device.index)`,
  `sp.py:323-329`). `copy_` therefore issues one `cudaMemcpyAsync` device-to-device whose source is an IPC mapping of
  a peer allocation.
- On this H100 a true same-device D2D copy is an SM kernel (M, lending notes; NVIDIA forum: "kernels are used for
  D2D"). A peer-sourced one should be a P2P copy-engine transfer: ParallelKittens, TRT-LLM DWDP and PyTorch's symmetric
  memory all pull peers with `cudaMemcpyAsync` and report no SM use.
- Not testable on one GPU.

**Interference (P + M):**
- Copy-engine traffic still uses HBM and power. DWDP on GB200 measured a dense GEMM +6.6% beside the pulls, and in
  short overlaps kernel time ×1.23 at clock ×0.80, which the authors put on "power-induced frequency throttling".
- Our stage replica lost ~10% of SM clock to DRAM traffic under the 700 W cap (M, `rig/stage_b`).
- So budget the overlapped qkv GEMM at +5..+20% (E). A ~1 ms idle timing at load can miss this, because the clock
  responds over milliseconds.

**Cheap fix that makes the check decisive:** time two more forms in `prepare_pulled_gather` and log them:
- copies only (7 pulls, no GEMMs);
- GEMMs only (8 block GEMMs on local data).

From those, overlap = (copies + GEMMs - pulled) / min(copies, GEMMs): near 1 means copy engine and no contention.

### 3. MEDIUM (performance): small SP sizes and 2,048-row GEMM blocks are untimed

**2,048-row blocks:** at 16K chunks each rank runs 8 GEMMs of 2,048 x 2,304 x 8,192. b38 measured no loss for 4
blocks of 4,096 rows (0.795 vs 0.792 ms, RESEARCH_LOG Nov 15). 2,048-row blocks are untested; wave quantization can
cost 10-30% (E).

**Small SP forwards:** 4,096-8,191 tokens give 512-1,023-row blocks and 8-16 MiB pulls.
- At 8 MiB a copy-engine copy runs at ~326 GB/s; ParallelKittens Figure 2, digitized, shows ~4 us of fixed cost
  per copy (P).
- Add the fence's eager NCCL floor (17-25 us), the outbox copy (`sp.py:374`) and ~16 host launches.
- The pulled form may lose to one 64-128 MiB all-gather plus one GEMM there.

**Fix:**
- Also time both forms at `ceil(min_tokens / tp)` rows at load.
- If the pulled form loses there, add a constant row threshold to `_pulls_gather`. It must be rank-symmetric: not a
  runtime measurement, which could differ across ranks.

### 4. LOW: outbox sizing

`rows = max(chunked_prefill_size, max_prefill_tokens or 0)` (`muse_spark.py:1975`) has three problems:
- **Oversizing.** It is larger than needed when `--max-prefill-tokens` exceeds the chunk; for example 131,072 gives
  256 MiB per rank instead of 32. Use the chunk size when chunking is on.
- **Zero rows.** `rows == 0` (chunking off and `max_prefill_tokens` 0) makes an empty outbox, and the IPC handle of a
  null pointer fails at load. Guard it.
- **None is not a risk.** `chunked_prefill_size` is `Optional[int]` (`arg_groups/fields/schedule.py:52`), but the
  memory hook always resolves it to an int (`arg_groups/memory_hook.py:93-170`).

Forwards larger than the outbox fall back to the all-gather. The test (`sp.py:412`) is identical on every rank, so
this is safe.

### 5. LOW: outbox placement; a second IPC manager

**Placement:**
- The outbox comes from torch's caching allocator after weight loading (`sp.py:304`). It may be carved from a large
  cached segment.
- Then that whole segment is exported to 7 peers, and `empty_cache()` before KV sizing (`utils/common.py:427`)
  cannot release its free part. That shrinks the KV pool by an unknown amount.
- Fix: a private pool, `pool = torch.cuda.MemPool()` + `with torch.cuda.use_mem_pool(pool):`, keeping `pool` alive.
  The outbox then gets its own segment.

**Two managers:**
- This module has its own `IPCManager` (`sp.py:285-290`), as lending does (`muse_spark_expert_lending.py:180-183`).
- If the outbox shares a segment with a lent bank, a peer opens one handle through two managers. That is safe: the
  CUDA driver API says "If the memory handle has already been opened by the current context, the reference count on
  the handle is incremented by 1 and the existing device pointer is returned" (cuIpcOpenMemHandle,
  docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html, fetched).
- Sharing one manager is cleaner.

### 6. LOW: `prepare_pulled_gather` skips the eligibility check

- The timing calls `_pulled_gather_matmul` directly (`sp.py:340-344`), without `_pulls_gather`'s checks (quant method,
  dtype, bias).
- Muse's attention is BF16, so this is unreachable today.
- Fix: assert those checks before timing.

### 7. LOW: dynamo

- `_pulls_gather` refuses only during stream capture (`sp.py:413`). Streams and events inside `torch.compile` tracing
  would break the graph or fail.
- SP prefill is not compiled here.
- Fix: add `and not torch.compiler.is_compiling()`.

### 8. LOW: repository rules (`wt-ce/.claude/rules`; skill `sglang-runtime-context` rule 6)

**a. Keyword arguments:**
- `_pulled_gather_matmul(linear, shard, *, in_flight)` -> `(*, linear, shard, in_flight)`, with keyword calls at
  `sp.py:555-557` and in the `functools.partial` at `sp.py:342`.
- `_pulls_gather(linear, shard, bias)` -> keyword-only, and its call at `sp.py:554`.
- `tp_group.all_gather_into_tensor(output=..., input=...)` at `sp.py:378`. Optional: the module's existing calls are
  positional.

**b. Immutable:** `class _PulledGather(msgspec.Struct, frozen=True)` (`sp.py:270`). No field is reassigned.

**c. Module-state rule:**
- `_pulled_gather` + `global` (`sp.py:282`, `:299`) is a new module-level runtime global. Rule 6 says it belongs on a
  resources slot.
- It matches the file's own `_sp_config` / `_sp_state`. Say so in the PR body, or move it.

**d. Comments:**
- `sp.py:375-377`: see finding 1.
- The CE1 comment that restated the stream field is replaced in CE2 by a useful one (`sp.py:274-275`).
- The multi-line docstrings on private helpers (`sp.py:295-298`, `:367-369`, `:403-404`) are what the comment rule
  calls noise outside API surfaces. The module documents every helper this way, so this is optional.

**e. Clean:**
- No new `getattr` / `hasattr`.
- The help text and the hook agree, including 1 to tp_size - 1 (`layernorm_sp_hook.py:65-82`).
- Field order is kept.
- ASCII only.

### 9. LOW: shutdown

The cached `IPCManager`'s destructor runs at interpreter exit, possibly after CUDA teardown. As with lending's, that
can print an error at shutdown. It is not a serving issue.

## Verified, no finding

### V1. Cross-process ordering, every case (R)

| Case | Writes before reads | Reads before the next rewrite |
|---|---|---|
| Layer L to L+1 within a forward | Fence `sp.py:378` after the write `:374` on main. Every used pull stream `wait_stream(main)` after the fence (`:381-382`) | o_proj reduce-scatter or replicated all-to-all, enqueued on each reader's main after all its `main.wait_event` (`:395-396`). It completes on the writer only after every reader's kernel started |
| Last layer of forward F to layer 0 of F+1 | Same | The last layer's o_proj collective, then the MoE gathers and the exit / taps gathers |
| SP forwards of different sizes back to back | Each use writes and fences its own `elements` (`:373-378`); reads take `[:elements]` | Same |
| A non-SP forward in between | Not involved (`linear.py:619`) | Its collectives only add fences |
| Lending on / off, replicated o_proj on / off | Lending acts in the MoE stage on its own stream and reads only banks. The o_proj choice changes which collective fences | As above |
| Aux-hidden / taps and exit gathers | Do not touch the outbox | Add fences |
| Graph replay | The pulled form is never captured (V4) | — |

### V2. The NCCL property relied on (R, M)

**Which stream:**
- `all_gather_into_tensor` goes through `reg_all_gather_into_tensor` to PyNccl or torch.distributed
  (`distributed/parallel_state.py:1363-1371`, `:1289-1344`). AITER is ROCm-only.
- A blocking c10d collective runs on the calling stream in torch 2.14 (M, `rig/tests/sp_stream_probe.py`). PyNccl takes
  the current stream.

**Why each collective is a fence:**
- An all-gather on rank p completes only when it holds every rank's element. That element is sent by each rank's own
  kernel, which starts after that rank's earlier work on the same stream, including the outbox write.
- A reduce-scatter (every partial) and an all-to-all (a non-empty chunk from every rank) behave the same way.
- If torch moved collectives to an internal stream, `work.wait()` would still order the caller. Correct, as b38 noted.

### V3. Streams and allocator, including several copies in flight (R)

**No block is read before its own copy:**
- Every pull stream used in a forward waits for main after the fence (`sp.py:380-382`). `gathered` is allocated after
  all those waits (`:383`), so no earlier main-stream use of its block can overlap the copies.
- Each copy's event is recorded on its own stream immediately after it (`:388-391`). A stream completes its events in
  order, so the event of step s means that copy is done.
- Main waits for step s's own event before step s's GEMM (`:395-398`). The waits go in step order; when copies on
  different streams finish out of order this delays a GEMM but never lets one read early.

**Memory reuse:** `gathered` is freed at return while copies may still run. The caching allocator reuses a main-stream
block only for later main-stream allocations, whose kernels run after main's 7 waits. So no `record_stream` is needed.

**Events:** destroying a recorded, incomplete event is deferred by the driver.

**No deadlock:** main waits only on copy events, and copies wait only on the fence.

**Load-time timing leaves no state a forward depends on:**
- `in_flight` is passed per call. The struct's value comes from the flag and is not changed by the timing
  (`sp.py:334`, `:342`, `:556`).
- Every timed call ends with `torch.cuda.synchronize()`, so no pull stream has pending work.
- The outbox holds zeros that the first forward overwrites, then fences.
- The timing's `gathered` / `output` blocks are cached and released by `empty_cache` before KV sizing.
- Only the unfenced rewrite between timed calls remains (finding 1).

**Streams and connections:** 7 pull streams exist and `CUDA_DEVICE_MAX_CONNECTIONS=8` is set at launch
(`entrypoints/engine.py:1921`). Copy work has its own connections (`CUDA_DEVICE_MAX_COPY_CONNECTIONS`, default 8,
CC ≥ 8.0, P), so queue sharing between pull streams and the GEMM stream is not expected.

### V4. Graph capture and breakable prefill graphs (R)

- `_pulls_gather` is False while capturing (`sp.py:413`). The captured segment then calls `sp_exit_gather`, whose
  eager break (`:186`, `:203-204`) runs the NCCL all-gather at replay.
- No break function calls `column_parallel_g_matmul`.
- Warm-up forwards take the pulled form identically on every rank.
- Every condition in `_pulls_gather` and `in_flight` (one flag value) is rank-symmetric. So no rank takes a different
  form, which would hang the collectives.

### V5. Load-time path (R)

- The `all_gather_object` handshake runs on `cpu_group` (`sp.py:313-315`), from `post_load_weights` on every rank.
  TP1 is skipped (`muse_spark.py:1969-1972`).
- IPC handles (`kernels/jit/csrc/distributed/ipc.cuh:133-151`) carry (segment base, offset). Peers open them with
  `cudaIpcMemLazyEnablePeerAccess` (`:159`).
- The outbox lives for the process, so its segment is never freed (the driver API calls freeing before close
  undefined).
- Expandable segments are refused at load (`sp.py:305-309`). Lending's identical check passed on the judge.
- Validation (`layernorm_sp_hook.py:43-82`):
  - value 1 to tp_size - 1;
  - Muse and Marlin only;
  - SP required;
  - deterministic inference, CPU offload, the memory saver and DP attention are refused.
- The first timed call per form performs the first-use peer mapping. No published first-copy stall exists beyond IPC
  setup (P).

### V6. Numerics (E)

**Same class:** a cuBLAS BF16 GEMM with fp32 accumulation in both forms (on SM90 `bf16_gemm_backend` "auto" means
`F.linear`, `arg_groups/fields/exec_.py:291-299`, `quantization/unquant.py:597-614`; the pulled form uses `torch.mm`).

**Last bits can differ:** cuBLAS picks its algorithm by M, and split-K / stream-K change a row's K order. So bits may
differ between forms and between chunk sizes, as they already do for the gathered form across chunk sizes. The hook
refuses deterministic inference.

**Downstream:** nothing in the server assumes bit-identity: each rank uses its own heads, and KV, drafter and sampling
are judged by the agreement gate. `chain_pull.sh` compares within rounding, which is right.

## Stress switches worth adding to `chain_pull.sh` (rig; ordering, cheap)

**`RIG_PULL_LAG_WRITE`:** `torch.cuda._sleep(2e7)` on main before rank 1's outbox write. Readers must still get fresh
rows: this tests the fence.

**`RIG_PULL_LAG_READ`:** `torch.cuda._sleep(2e7)` on rank 2's pull stream(s) before the copies. The writer's next
rewrite must still wait: this tests the next collective.

Both must pass the within-rounding pair at in-flight 1 and 3. A forced second pulled use without a collective must
fail: that is the rewrite-side negative control.
