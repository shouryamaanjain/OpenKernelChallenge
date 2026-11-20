# Batch 49 job 1: first-use audit of patch-R (snap-R1) and patch-S2 (snap-S2)

**Question:** what runs for the first time inside a large eager SP prefill (≥ 4,096 rows; eager because prefill
graphs stop at 2,048 rows) rather than at load, during graph capture, or in the server's own warmup?

**Labels:**
- V = read in source or in the judge's Nov 15 startup log (`rig/logs/judge-b85da425.startup.log`);
- E = estimate;
- M = rig.

## What runs before timing (V)
1. **Load.** For S2 this includes `prepare` per MoE layer: gloo gathers, IPC opens, the one-row peer touch,
   `load_kernels()`.
2. **Prefill graph capture:** 42 shapes from 4 to 2,048 tokens, non-SP, experts over all rows.
   Then target-verify graphs bs 1-32 x 8 tokens, and draft-verify graphs. Then the DFlash sampling pre-warm.
3. **KV sizing:** after capture (`SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=True`). HiCache host pools are allocated
   here.
4. **The server's warmup:** ONE `/v1/chat/completions` of 151 tokens, run as a graph ("cuda graph: True"), then
   `/freeze_gc`, then "fired up".
5. **The harness:** `GET /health_generate` (a 1-token eager prefill, "cuda graph: False"), `GET
   /get_server_info`, then the rung starts.
   - **There is no warmup conversation.** `/serving`: 32-user rung reps 1, 1 conversation per slot; check runs at 32
     users the same.
   - In a scored run the rungs are 1 / 4 / 16 / 32 users with reps 3 / 3 / 3 / 1, so a first-use cost lands in the
     first rep of the first rung.
   - The 32-user check's first wave starts all 32 first turns at t = 0. Its first 16K-row chunk is the first
     eager SP forward, and **any one-off stall there shifts every first-turn TTFT** (TTFT first p90 and wall alike).

## Inventory: first use inside the first eager SP forward
| # | Item | Tree | First reached on the judge | Baseline (Nov 15 patch-M) paid it in the timed run? | Cost | Load-time fix |
|---|---|---|---|---|---|---|
| 1 | **The NCCL communicator of `tp_group.device_group`** (torch ProcessGroupNCCL) | all | `init_process_group` is called without `device_id` (parallel_state.py:2517), so torch creates each group's NCCL comm lazily at its first collective. Capture uses PyNccl and custom AR; the 151-token warmup is a graph replay; `/health_generate` all-reduces through custom AR. **The first `device_group` collective is the first SP chunk's `sp_entry_scatter` / `sp_gather_shards`** (V for routing: `_all_gather_into_tensor` / `_reduce_scatter_tensor` go to `device_group` when PyNccl is disabled, parallel_state.py:1116-1131 / 1289+). Then NCCL's runtime connect sets up the ring channels at that first collective | **yes** (same SP collectives); not a regression | E 0.3-2 s: comm init + ring connect + buffer allocation, once, on the first chunk. That moves TTFT first p90 and wall by the same amount, i.e. **up to +1.4% tok/s if removed** | warm the group at load (below). **Verify first** on the rig: `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT`; the "Init COMPLETE" line for the TP group should come after "fired up" |
| 2 | R's `_collective_stream` (high-priority side stream, `functools.cache`, layernorm_sp.py:391) | R, S2 | first pipelined SP layer | no (new in Q / R) | about 10-100 us | optional: call it once in `configure_sp` |
| 3 | cuBLAS / cuBLASLt for new GEMM shapes (shard rows; R's sub-blocks M = rows / parts) | all | first SP chunk | yes (shapes vary per chunk anyway) | heuristics only, no compile; us per call | none |
| 4 | First-touch allocations of 16K-row activations (gathered expert input 128 MiB, partials, route table, qkv gathers) | all | first SP chunk | yes | caching-allocator growth: a few `cudaMalloc`, ms | none |
| 5 | Triton specializations on the SP path (routing fallback `muse_spark_routing.py`, `muse_spark_post_expert_finalize_triton.py`) | all | only if an SP-only M breaks the divisibility-16 specialization the capture shapes established | likely none; unproven | 1-5 s per new specialization, if any | caught by the diff test below |
| 6 | JIT modules | R, S2 | **none found SP-only** (see below) | n/a | n/a | n/a |

**Checked: no SP-only first use (V unless marked):**
- **Expert kernel variants** `rows8 / rows32 / full / route_rows` (`_variant(num_tokens)`, keyed by build, not by
  size):
  - `route_rows` (> 1,024 tokens) is compiled by the 1,025-2,048-token prefill graphs (non-SP, experts over all
    rows);
  - `full` by ≤ 1,024-token prefill graphs;
  - `rows8` / `rows32` by verify and decode.
  - The rig's cache holds all four.
  - SP's gathered call and S2's borrowed call (any `num_slots`) use these same modules.
  - The route-row **layout kernels** (`route_counts / route_starts / route_rows`) live in the `route_rows` module, so
    they are compiled with it.
- **F1** `muse_spark_rms_norm_torch_order_{4096,8192}_{true,false}`: keyed by width and weight.
  - The SP path's pre-expert norm (`_forward_sp_experts`: `self.pre_expert_norm(expert_input)`) is the same module
    instance the non-SP Marlin prefill runs "normed_early" for 129-2,048-token graphs (muse_spark.py:1043-1052).
  - Other norms run in every mode.
  - Compiled in capture (E-high; the rig cache shows all four).
- **Verify attention, router GEMM, routing JIT** (`muse_spark_routing_8_8_0_{1,4}`), norm-residual / all-gather
  fusions: decode / verify / ≤ 2,048-token paths, captured.
  - The SP router runs on the shard (≤ 2,048 rows at a 16K chunk), within the captured range.
  - `_use_split_bf16_router` switches by M, also within capture.
- **HiCache JIT** (`hicache*`, keyed by element size, not by count): the warmup request's prefill writes through
  (default `write_through`), so the write path compiles before ready (E).
  - The load-back path first runs in later turns (baseline, unchanged by R / S2).
- **S2 lending:**
  - `muse_spark_expert_lending` is now loaded in `prepare` (V; measured 7.9 s cold);
  - peer access is touched per mapping at load;
  - scratch, readback / pull streams and the `released` event are created at load.
  - Runtime first uses left: `torch.bincount` and `.cpu()` on the readback stream (precompiled ATen, us), and the
    first real 28 MB pull (no setup left).
  - **Nothing in S2 remains to compile at runtime.**
- **`muse_spark_all_gather` / `gemm_ag`:** small-M (≤ 512 / 64 rows) projection gathers, decode only.

## The one fix worth making (item 1): about 6 lines, at load, on every rank, before KV sizing
`device_group` collectives are what SP uses eagerly. One small all-gather plus one reduce-scatter creates the comm and
connects the ring, and its buffers are then charged before KV sizing (today they appear mid-run, after KV sizing).

In `layernorm_sp.py`:
```python
def warm_up_collectives() -> None:
    """Create the TP group's NCCL communicator and connect its ring now: SP's first
    eager collective is otherwise the first in the group, inside the first prefill."""
    tp_group = get_parallel().tp_group
    shard = torch.zeros(1024, dtype=torch.bfloat16, device="cuda")
    gathered = shard.new_empty(1024 * tp_group.world_size)
    torch.distributed.all_gather_into_tensor(gathered, shard, group=tp_group.device_group)
    torch.distributed.reduce_scatter_tensor(shard, gathered, group=tp_group.device_group)
```

Call it once, where Muse configures SP: muse_spark.py, right after `layernorm_sp.configure_sp(...)` (line ~1457)
**if** that runs after distributed init on all ranks. Otherwise call it at the top of `post_load_weights`:
```python
        if layernorm_sp.layernorm_sp_enabled():
            layernorm_sp.warm_up_collectives()
```

Notes:
- It is collective: every rank runs `post_load_weights`.
- It is harmless if the comm already exists.
- It is ordinary initialization, like graph capture or the warmup request; it does no model work.
- **Expected:** TTFT first p90 and wall about -0.3..-2 s at every load level's first rep (E). Worth measuring on the
  rig first. If the rig shows "Init COMPLETE" before "fired up" already, drop it.
- Optional (item 2): `_collective_stream(torch.cuda.current_device())` in the same place. Micro.

## The empirical check that settles all of this (rig, about 15 min, after the GPU chain)
1. Start the server with the judge's flags, plus `SGLANG_JIT_CACHE_DIR=$(mktemp -d)`, `TRITON_CACHE_DIR=$(mktemp -d)`,
   `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT`. Wait for "fired up"; send one `/health_generate`.
2. Snapshot both cache dirs (`find ... -newer` marker, or `ls -R > before.txt`).
3. Send one 16,384-token prompt, then the same prompt again with the cache flushed (`/flush_cache`), and a third with
   about 6,000 tokens.
4. **Read:**
   - new cache entries after step 3 = first-use compiles on the SP path;
   - TTFT(first 16K) - TTFT(second 16K) = everything one-off (compiles, NCCL init, allocator growth);
   - an NCCL "Init COMPLETE" line after "fired up" confirms item 1.
- Run it on snap-R1 and snap-S2. A gap under about 0.1 s and no new cache entries means nothing is left.
