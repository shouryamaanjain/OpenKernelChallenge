# Review: pipelined SP attention collectives (wt-b `layers/layernorm_sp.py`, Batch 38)

**Reviewed:** `wt-b/python/sglang/srt/layers/layernorm_sp.py` as on disk on Nov 15 at 06:40: `_pipeline_parts`,
`_CollectiveStream`, `_row_spans`, `_gather_matmul_into`, `_matmul_reduce_scatter_into`, the two `eager_on_graph`
wrappers and their call sites.

**Read alongside:**
- `breakable_cuda_graph.py`: `eager_on_graph`, `_weak_ref_if_tensor`, `_copy_output`, `BreakableCUDAGraph.replay`.
- `parallel_state.py`: `all_gather_into_tensor`, `reduce_scatter_tensor`, `_reduce_scatter_tensor`.
- `pynccl.py`: `_resolve_stream`.
- torch 2.14.1's `ProcessGroupNCCL.Options` in the judge image.

**Labels:** V = verified by reading; E = my inference; M = the coordinator's rig measurement.

## Verdict
Correct as written. Every cross-stream read is ordered after its producer, and every allocation the side stream
touches is joined back to the main stream before the function returns. The capture and replay contract of
`eager_on_graph` is met.

What needs a change before shipping:
1. **Gate the pipeline off in deterministic-inference mode** (F1).
2. **Make the side stream high priority**, or at least decide it (F5).

What a maintainer would ask for: its own switch instead of `eager_collectives`, the torch dependency stated, and a
two-GPU test (M1-M4).

## Ordering and lifetime: checked, no hole found (V)
**Gather path (`_gather_matmul_into`):**
- `side.wait_stream(main)` comes before any sub-collective. This orders the shard's producer.
- It also orders every earlier main-stream kernel that used memory now handed out as a `block`. The blocks are
  allocated after the wait, and nothing is freed inside the call.
- Each GEMM waits for its own arrival event. The last `main.wait_event(arrivals[-1])` orders every side-stream write
  before any later main-stream work, because the side stream runs its sub-collectives in order.
- **Lifetime:** `blocks`, `shard` and the arrival events can be freed as soon as the call returns. They live in the
  main stream's allocator pool, and any reuse is a later main-stream kernel that runs after that wait.
- `record_stream` is therefore unnecessary here.

**Reduce-scatter path (`_matmul_reduce_scatter_into`):**
- `side.wait_stream(main)` after each sub-GEMM orders that partial, and also the caller's `output` allocation.
- `partials` stays referenced until `main.wait_stream(side)` is enqueued.
- The `x_rows[:, lo:hi].reshape(...)` copies are main-stream only.

**Which stream the collectives run on:**
- `tp_group.all_gather_into_tensor` / `reduce_scatter_tensor` go through `reg_*` custom ops into PyNccl or
  torch.distributed.
- PyNccl takes the *current* stream (`_resolve_stream` -> `get_current_device_stream_fast`), i.e. the side stream
  inside `with torch.cuda.stream(side)`.
- torch.distributed's blocking collective runs on the calling stream in torch 2.14 (M).
- If a later torch moved it to c10d's internal stream with `work.wait()`, the arrival events would still be recorded
  after the collective: correct, only slower.

**Two streams, one communicator:**
- NCCL kernels of the TP communicator are never in flight on both streams at once. The side stream waits for main
  before its first sub-collective, and main joins the side stream before returning.
- Main's own TP collectives (the MoE gather / scatter, exit gathers) are therefore always ordered against the side
  stream's.

**Breakable graphs (V):**
- The pipelined path runs only through the two `eager_on_graph` wrappers, and only when `eager_collectives` is set
  (Muse + Marlin). So during capture only `_zero_output` runs and nothing touches the side stream.
- The stub returns `None`, so `captured_output` is `None` and `_copy_output(None, None)` returns `None`. Replay writes
  in place into the weak-referenced `output`, which is the contract the existing `_eager_all_gather_into` already
  relies on.
- The weak references:
  - `output` and `shard` (or `x`) are allocated inside the preceding segment, from the graph pool, so their
    addresses are stable.
  - The allocator may hand `shard`'s / `x`'s block to a tensor of the *next* segment. That is safe because the break
    function, including its side-stream work, is fully joined into the replay stream before the next segment
    replays.
- `parts` is a capture-time int, fixed per bucket. The break function's own allocations (blocks, sub-GEMM outputs,
  partials) come from the normal caching allocator, not the graph pool.
- `torch.cuda.current_stream()` inside the replayed break function is the replay stream (`BreakableCUDAGraph.replay`
  replays segments and break functions on the same current stream).
- **Reachability:** with the candidate's `--cuda-graph-max-bs-prefill 2048` the path is never captured; P > 1 needs
  >= 8,192 rows. With default graphs (max_bs = `chunked_prefill_size` = 16,384) it is captured for the 8,192-16,384
  buckets. That combination is untested (test T3).

**Ranks:**
- `parts` depends on `_sp_config.eager_collectives`, the linear's static properties, and the padded row count. All
  three are identical on every rank (V), so every rank issues the same sub-collectives in the same order.
- The column path uses `get_parallel().tp_group` while the linear's own group is `attn_tp`. They are the same group
  whenever SP runs: the hook rejects DP attention (V). Pre-existing.

**Row counts:**
- Padding to a multiple of tp happens before either path.
- `_row_spans` splits unevenly when rows % P != 0. That is fine because every rank gets the same spans.
- P >= 2 needs >= 128 MiB, i.e. >= 1,024 rows per rank at K = 8192, so a zero-length span cannot occur at Muse's
  widths. It could only occur for K > ~4M.

## Failure scenarios (ordered by how likely they bite)
**F1. Deterministic-inference mode changes results with batch size.** Severity: a broken contract.
- Trigger: `--enable-deterministic-inference` (or `SGLANG_ENABLE_DETERMINISTIC_INFERENCE=1`) with
  `--enable-layernorm-sp` on Marlin experts. Nothing rejects the pair (V: no check in `layernorm_sp_hook.py`).
- In that mode `reduce_scatter_tensor` is `all_reduce(input.clone())` plus a narrow (`parallel_state.py:1134-1144`,
  V).
- The pipeline turns one all-reduce of [16384 x 8192] into four of [4096 x 8192]. A ring all-reduce's per-element
  summation order depends on the element's chunk within the message (E, ring structure), so element offsets change
  with P.
- P depends on the batch's row count, so the same token's o_proj output differs between a 16K-row chunk (P = 4) and
  an 8K-row one (P = 2). That is exactly what deterministic inference promises not to do.
- Ranks still agree, so it is not a hang.
- **Fix:** `_pipeline_parts` returns 1 when `envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()`. Two lines.

**F2. A collective inside the sub-GEMM would put two kernels of one communicator on two streams.**
- Today `UnquantizedLinearMethod.apply` issues no collective, so this cannot happen (V).
- `_is_plain_half_linear` is the only gate, though. Any future participant whose `quant_method.apply` (or a wrapper
  around it, e.g. a LoRA or split-K path) issues a TP collective would run it on main while the side stream still
  has sub-collectives queued.
- Also any later change that drops the final join to overlap further, e.g. `_matmul_reduce_scatter_into` returning
  before `main.wait_stream(side)` so the next layer's GEMM overlaps the last sub-reduce-scatter.
- **Effect:** two NCCL kernels of the same communicator in flight on different streams, which ranks may schedule in
  different orders. Hang, or corrupted collectives (E, NCCL's rule that operations on one communicator must be
  ordered).
- **Guard:** run the side collectives on their own communicator (`torch.distributed.new_group(..., backend="nccl",
  pg_options=...)` over the TP ranks). That removes the hazard entirely and also gives a place to set
  `config.max_ctas` (see `nccl.md`). Otherwise, a comment at the join stating the invariant.

**F3. The rig's "bit-identical at P = 1..8" does not carry over to the judge's GEMMs.**
- The sub-GEMMs have M = 2048-8192 instead of 16,384, and cuBLAS picks its algorithm (tile, split-K) by M. If the H200
  picks a split-K variant for a smaller M, the per-element K order changes (E).
- Also, a ring reduce-scatter keeps each owner's summation order across sub-calls, but an NVLS reduce-scatter (if the
  tuner ever picks it at 64 MiB and not at 256 MiB) would not (E).
- Same numerics class either way. But the docstring's "results match the unsplit path" is a claim only the judge's
  hardware can confirm.
- **Fix:** reword it to "rows are independent, so outputs match up to cuBLAS's per-M algorithm choice". The judge
  check's agreement gate covers the rest.

**F4. `TORCH_NCCL_BLOCKING_WAIT=1`, or a blocking communicator config, silently removes the overlap.**
- A blocking wait makes each sub-collective return only when done, so the GEMMs are enqueued after the transfers
  (E). Correct but slower than unsplit: P collectives plus P GEMMs serialized.
- Not set on the judge as far as the startup log shows. Worth one line in the docstring of `_gather_matmul_into`.

**F5. Default-priority side stream: the collective can start late behind a GEMM that fills the GPU** (performance,
judge-only).
- When sub-GEMM b occupies all 132 SMs, the CTAs of sub-collective b+1 are only scheduled as GEMM CTAs retire. Then
  NCCL's 16-32 CTAs (E) hold SMs through the GEMM's last wave and stretch it (wave quantization).
- The PyTorch async-TP write-up says this slowdown "can exceed the percentage of resources consumed by the
  communication kernels" (read). A user report on H100 saw a GEMM fall from about 80% to about 47% MFU next to a
  24-block all-gather (read, forum summary).
- `pipeline_model.log` shows P = 4 still saves 15-18 ms per 16K chunk at a 1.7x GEMM slowdown, against 34-36 ms
  with none.
- **Fixes:**
  - `torch.cuda.Stream(priority=-1)` for the side stream, so NCCL's CTAs are scheduled first. One argument; decide
    it on the judge.
  - Cap NCCL's CTAs on a dedicated communicator (`config.max_ctas`, exposed in torch 2.14: V).
  - For the all-gather only: NCCL 2.30.7's zero-SM AllGather on copy engines (`NCCL_CTA_POLICY_ZERO`; torch exposes
    `config.cta_policy`, V; requirements unverified).

**F6. Rank or device assumptions in `_CollectiveStream`.**
- One process-wide stream, created on whatever device is current at the first call.
- Fine for SGLang's one-device-per-process workers. Wrong if a process ever drives two devices (some single-process
  multi-GPU tests). Key it by device index.

## What a maintainer would ask (readability)
- **M1. `eager_collectives` now means two things:** "collectives run between graph segments" and "pipeline the
  attention collectives". Give the pipeline its own `_SPModelConfig` field (or an `SGLANG_OPT_*` switch per the
  env-var conventions), set in the Marlin branch. P (or the 64 MiB sub-collective size) belongs beside it with a
  measured basis, not "Arbitrary".
- **M2. State the cross-library dependency where it is used:** "a blocking c10d NCCL collective runs on the calling
  stream (torch >= 2.x), so the side stream carries the transfers".
- **M3. `column_parallel_g_matmul` / `row_parallel_gbar_matmul` now hold four implementations each** (CUTLASS SM100,
  torch symm-mem, pipelined, plain). A small dispatch helper returning the chosen route would keep each function
  readable; the pipelined route is about 15 lines of conditions.
- **M4. A two-GPU test:** pipelined vs unsplit for P = 1, 2, 3, 4 at uneven row counts, eager and breakable-graph
  replay. Multi-GPU CI runs it; the rig cannot.
- **Style:**
  - `_CollectiveStream` is a mutable class-attribute singleton; `functools.cache` on a per-device function reads
    better ("prefer stateless").
  - Calls to the wrappers are positional; the rule asks for keywords, and `eager_on_graph` handles kwargs
    (`captured_kwargs`).
  - The module docstring still lists only "fused matmul + collective fast-paths".

## Tests I would add before a judge run (rig, multi-rank on one GPU)
- **T1.** Uneven spans (rows % P != 0), P = 3, padded counts (M % tp != 0): bit-identity against unsplit (the
  coordinator ran P = 1, 2, 3, 4, 8 at even counts).
- **T2.** Deterministic mode: with the F1 fix, the path must stay unsplit.
- **T3.** Breakable-graph capture with a bucket >= 8,192 rows (default graphs), replay vs eager: hidden states
  bit-identical.
- **T4.** Two back-to-back forwards with different P (16K, then 8K): no hang, outputs match unsplit.
