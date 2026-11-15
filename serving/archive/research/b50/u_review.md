# Batch 50: patch-U (= patch-S2 + `--layernorm-sp-replicate-o-proj`) for check 3

**Tree:** snap-U1 (5 files differ from snap-S2; sha 14d9bd305f36e599 verified).
- `_all_to_all_matmul_into` is identical to the wt-d version reviewed in Batch 43, plus the Batch 45 flat-view fix.

**Labels:**
- V = source or judge JSON / log;
- E = estimate;
- M = measured by you.

## Short version
- **No correctness or crash finding** in the delta.
- **Its load step fixes Batch 49's item 1 for free:** the o_proj all-gather at load creates the TP group's NCCL
  communicator, and the probe all-to-all connects all point-to-point channels. Both happen before KV sizing.
- **Memory: 0.77 is safe for the gate but likely short on KV.**
  - The point-to-point buffers (7 x P x 12 MiB = 1.3 GiB at P = 16, 2.6 GiB at P = 32) also come out of the KV pool,
    so 17.0 GB becomes 14.4-15.7 GB: 2.6-2.9M tokens, against a 32-user working set of about 2.75M (Batch 40).
  - **Use 0.78.** That gives 2.9-3.1M tokens; over-stock is about -2.1..-2.9 GB if S2 lands at -9.0..-9.8.
  - 0.79 is also under the gate unless S2 lands above about -6.4 GB.
- `mem-fraction-static` is passed twice (0.73, then 0.77/0.78).
  - The API takes a JSON object of flags. I could not confirm from the okc binary whether the CLI keeps the last
    value (E: likely, as a Go map).
  - **If 0.73 wins, KV drops to about 11-12 GB (2.0-2.2M tokens), and U is judged on a spilling pool.** The judge
    JSON's `serving_flags` will show the value used.

## Job 1: what can go wrong on the judge that the rig cannot show

### (a) The all-to-all (V for the path; E for times)
**Path:**
- `tp_group.all_to_all_single(flat, flat)` goes to `reg_all_to_all_single`, then `_all_to_all_single`.
- In eager mode PyNccl is disabled, so it calls `torch.distributed.all_to_all_single(out, in,
  group=device_group)` with **no split lists** (parallel_state.py:1203-1209).
- torch 2.14 `all_to_all_single` without splits takes `all2all_single_equal_split`, i.e. `ncclAlltoAll` (NCCL ≥ 2.28;
  Batch 45, nccl.cpp:761-790).
- NCCL 2.30.7 turns `ncclAlltoAll` into 8 send + 8 recv point-to-point tasks (enqueue.cc:3070-3080). The copy-engine
  branch needs CTA policy ZERO, which is not set.
- So it is the same machinery as Batch 45: per peer, `nChannelsMin = p2pnChannels / 8` channels (2 at P = 16, 4 at
  P = 32).
  - 4 MiB / 2-4 = 1-2 MiB per channel, below the 16 MB widening threshold, so no widening.
  - SIMPLE protocol (4 MiB > nChannels x 16 KB).
  - The 7 peers sit on different rounds, so on different channel bases: 14-28 CTAs run concurrently.

**Time** for 7 x 4 MiB out + 7 x 4 MiB in per rank:
- 28 MiB across 14-28 channels at 20-45 GB/s per channel, capped by NVLink at about 370-450 GB/s, is 50-100 us;
  plus 20-30 us fixed (launch, 16-op group). **About 0.07-0.13 ms.**
- It depends on P (16 or 32: unknown on the judge; readable from the startup memory, below) and on the per-CTA copy
  rate.
- Plus B2's two layout copies (outgoing `reshape` and the `features` reshape: 32 MiB each, about 15 us each on H200)
  and the `F.pad` when the row count is not aligned.
- **B2's collective cost: about 0.1-0.16 ms.**

**Against what it replaces:**
- 256 MiB reduce-scatter: 0.67 ms unpipelined; about 0.45 ms effective after R's pipelining, plus the NCCL-under-GEMM
  slowdown of R's sub-block o_proj GEMMs.
- B2 runs one o_proj GEMM ([T/8, 8192] x [8192, 8192]^T: the same FLOPs as [T, 1024] x [1024, 8192]^T, but
  K = 8192 instead of 1024, usually as fast or faster) with nothing co-running.
- **Saving about 0.3-0.4 ms per layer at 16K rows (E).** Yes, it beats the pipelined reduce-scatter.
- **At the later-turn SP batches** (about 6.1K rows, where R does not pipeline: `_sp_parts` = 1 below 8,192 rows):
  RS of 96 MiB at about 0.25-0.3 ms becomes about 0.06 ms + copies. **About -0.2 ms per layer.**

### (b) Memory: the arithmetic
**Rule** (RULES; judge-confirmed): `over_stock_gb` moves 1.41 GB per 0.01 of `--mem-fraction-static`. Memory
allocated before KV sizing comes out of the KV pool, not out of over-stock; only runtime allocations above the
static fraction move over-stock.
- Stock runs at 0.85 (judge JSON `launch_flags`). Nov 15: 0.73 gave -9.4 GB (b85da425) / -9.3 GB (724b81b5).

**Before KV sizing (static, from the KV pool):**
- **full o_proj weights:** 62 x 8192 x 8192 x 2 B = **8.32 GB** (`_replicate_o_proj`).
  - The kept shard (62 x 16.8 MB = 1.04 GB) is not new; it stays for non-SP forwards.
  - The full weight duplicates it in its own columns, so the delta is 8.32, not 9.36. The shard is not counted twice
    in the delta, but 1.04 GB of the 8.32 duplicates it (unavoidable: a column slice is not contiguous).
- **load transients:** `shards` 134 MB + the permute copy 134 MB per layer, freed and reused per layer. Cached at
  most about 0.27 GB, and returned before sizing if the cache is emptied (it is, around capture).
- **point-to-point buffers from the probe:** 7 peers x P channels x 12 MiB (receive 10 MiB: LL 0.5 + LL128 4.7 +
  SIMPLE 4, rounded to 2 MiB; send 2 MiB) = **1.31 GiB (P = 16) or 2.63 GiB (P = 32)**.
  - **Does the tiny probe allocate all of them?** Yes (V, Batch 45). The first point-to-point operation to a peer
    pre-connects all of that peer's channels (enqueue.cc:2651-2680), whatever the message size. The buffers are
    fixed-size per connection, so larger messages later allocate nothing.
  - The probe sends a nonzero element to every peer and receives from every peer, so both directions to all 7 peers
    are connected.
- **the TP group's NCCL communicator and ring buffers** (from the load-time all-gather): **new at load** (they were
  created mid-run on the first SP chunk before). Ring channels x 2 peers x about 9-10 MiB is a few hundred MB, now
  inside the static budget.
- **lending scratch 0.86 GB:** already in S2.

**KV pool at 0.77** (your 19.68 GB S2 figure):
- 19.68 - 8.32 + 5.64 (0.04 x 141) = 17.0 GB, **minus the point-to-point buffers (1.3-2.6)** = **14.4-15.7 GB**.
- At about 183K tokens per GB (your 3.1M at 17 GB): **2.6-2.9M tokens**, against about 2.75M of working set at 32
  users (Batch 40, from the calibrated model).
- At 0.78: 15.8-17.1 GB, **2.9-3.1M**. At 0.79: 17.2-18.5 GB, 3.15-3.4M.

**Runtime (moves over-stock), compared with S2:**
- B2 lowers the peak attention-side transients: a [T, 8192] partial (256 MiB) becomes outgoing + incoming + features
  + output, 4 x 32 MiB. About -0.1 GB at 16K rows, if that is the peak.
- Lending's 0.44 GB of transients are already in S2.
- So **U(f) ≈ S2's over-stock + (f - 0.73) x 141 - 0.1**:

| f | S2 = -9.8 | S2 = -9.0 | S2 = -7.5 (S2 worse than predicted) |
|---|---|---|---|
| 0.77 | -4.3 | -3.5 | -2.0 |
| **0.78** | **-2.9** | **-2.1** | **-0.6** |
| 0.79 | -1.5 | -0.7 | +0.8 |

- The gate is +2.0. All cells pass. 0.79 has about 1 GB of margin in the worst column.
- **0.78 is the best balance:** it holds the working set at P = 16 or 32, and keeps ≥ 2.6 GB of margin unless S2 is
  far off.

**KV spill if short** (E):
- About 5% too few tokens means some later-turn prefixes load back from the HiCache host pool: about 4.1 KB per
  token on the full layers, PCIe at about 20 GB/s, about 16 ms per 80K-token prefix, partly overlapped.
- Expect cache hit 0.92 -> 0.89-0.91, TTFT later +0.05..+0.2 s, and -0.1..-0.5% tok/s.
- At 2.0-2.2M tokens (the 0.73-wins case) it is several times that.

### (c) First-use costs left in the timed run (V)
**None new.**
- The communicator: at load, via the o_proj all-gather.
- The point-to-point channels: at load, via the probe.
- `torch.mm` on [T/8, 8192] x [8192, 8192]^T: cuBLAS, no compile, heuristics only.
- The eager-on-graph wrapper: Python.
- **Side benefit:** Batch 49's item 1 (the TP group's NCCL communicator created lazily at the first SP chunk, E
  0.3-2 s on every first-turn TTFT) is gone in U, and only in U. So part of U's TTFT gain over S2 may come from that
  (see job 2's signatures).

### (d) The load-time all-gather (V for backend; E for time)
**Backend:**
- `GroupCoordinator.all_gather_into_tensor` -> `reg_all_gather_into_tensor` -> `_all_gather_into_tensor`.
- At load PyNccl is disabled and symmetric memory is not enabled, so it is
  `all_gather_single(output, input, group=device_group)`, i.e. **the torch NCCL device group**
  (parallel_state.py:1334-1343).
- Its first call creates that group's communicator (no `device_id` at `init_process_group`), and the ring connects.

**Time:**
- Communicator creation 0.3-2 s once.
- 62 ring all-gathers of 134 MB (each rank receives 117 MB): about 0.4 ms each at about 330 GB/s, about 25 ms.
- 62 permute-copies of 134 MB: about 0.3 s.
- **Startup +1-3 s.** It runs inside `post_load_weights` (before packing and lending's `prepare`), the same on all
  ranks.

### (e) Correctness (V)
**Indexing:**
- `x.view(parts, tp, rows/parts, K).transpose(0, 1)` sends owner d the rows `p*block + d*rpp + i` in (p, i) order.
- That is exactly the block-cyclic reduce-scatter's output order: `_matmul_reduce_scatter_into` scatters part p's
  block, and owner d gets `[p*block + d*rpp, +rpp)` into `output[p*rpp : (p+1)*rpp]`.
- Chunk r of `incoming` holds rank r's head outputs for my rows in the same order. `features[i, r*K:(r+1)*K] =
  incoming[r, i]` meets `full_weight[:, r*K + k] = shard_r[:, k]` (permute(1, 0, 2) of [tp, N, K]). So `output =
  sum_r x_r @ W_r^T`.
- Correct for parts = 1 / 2 / 4. `rows % parts == 0` holds because `_padding_multiple = tp x 4`.

**Padding:** pad rows of x are zeros, so their output rows are zeros, the same as the reduce-scatter path's. They
are dropped at the exit gather.

**Copies:**
- `outgoing.reshape` copies (it is a transpose).
- `features.reshape(rows, tp*K)` copies too: `transpose(0, 1)` of `incoming.view(tp, rows, K)` is not contiguous.
  That is one hidden 32 MiB copy at 16K rows.
- `full_weight.t()` is a view; cuBLAS takes it as op T. No copy.
- `out=output` is contiguous bf16 [rows, N]. Dtypes match (bf16 throughout). No hidden cast.

**Graph capture:**
- `eager_on_graph(capture_stub=_zero_output)` captures a stub and runs eagerly on replay. That is the breakable
  prefill backend.
- The capture warm-up runs the real function with PyNccl enabled. The flat views make PyNccl's numel-based chunking
  correct (the wt-d crash, Batch 45).
- **On the judge SP never runs in capture** (SP ≥ 4,096 rows, graphs ≤ 2,048).

**Ordering with R's pipelined qkv gather:**
- That gather runs on `_collective_stream` and is joined back to main before attention (`main.wait_stream(side)`).
- The all-to-all is issued after, from main, onto the same torch process group's internal NCCL stream.
- Collectives and point-to-point ops on one communicator are enqueued in the same host order on every rank, so no
  mismatch.

**Lending:** independent. Copy-engine pulls, no NCCL; the MoE all-gather / reduce-scatter and the all-to-all
serialize in issue order on the communicator.

**Deterministic inference: refuse the flag.**
- Today's deterministic path makes the reduce-scatter an all-reduce with offset-ordered summation (`_pipelined_row_bytes`
  returns 0).
- B2's single GEMM over [rows, 8192] lets cuBLAS pick the kernel by `rows`, so a token's sum order depends on the
  batch. Not batch-invariant.
