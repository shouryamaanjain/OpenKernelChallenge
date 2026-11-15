# Moving a lent expert on the judge (Batch 45, job 2)

**Labels:**
- V = verified in source: torch 2.14 (`b45/ext_torch/`), NCCL tag v2.30.7-1 (`b45/ext_nccl/v2307/`), or wt-e;
- R = published or secondary, not checked by us;
- E = estimate;
- M = measured (recorded routing, CPU).

**Scope:** what wt-e's `_ship` does on 8 x H200 (NVSwitch, NCCL 2.30.7); what a 28.3 MB expert costs to move; the
alternatives; and the check that settles it.

## Answer first
1. **NCCL moves one 28.3 MB expert on only 2-4 CTAs, so it is CTA-bound, not link-bound (V for the logic, E for the
   speed).**
   - In an 8-rank communicator, a send gets `p2pnChannels / 8` channels, and it is not widened below 16 MB per
     channel.
   - Expect **0.18-0.38 ms per layer if there are 32 p2p channels, 0.33-0.73 ms if there are 16**, on the critical
     path. That is 25-100% of the ~0.72 ms per-layer gain at 16K rows.
   - Four disjoint pairs, or a donor lending two, take the same time as one pair.
2. **The NCCL path also costs KV memory before KV sizing (V for the formula, E for the count).**
   - `warm_up()` pre-connects all 7 peers: 7 x P x 12 MiB, where P is the number of p2p channels per peer.
     - P = 16: 1.3 GiB per GPU; P = 32: 2.6 GiB per GPU.
   - On top of that, the scratch is allocated at the full 32-expert size: 0.9 GB per GPU.
3. **Recommendation: the borrower pulls the expert with a copy-engine `cudaMemcpyAsync`, from the donor's static
   weights mapped by CUDA IPC at load.**
   - It uses no SMs, so it can run beside the persistent expert kernel.
   - It needs no donor action, no barrier and no NCCL buffers.
   - About 0.08-0.15 ms (R/E), hidden behind the borrower's main expert call (about 0.5 ms or more even at 4K rows,
     on the idlest rank).
   - **Expected net: +0.2..+0.4 ms per layer at 16K rows over the NCCL path (+1.2..+2.4% score, E).**
   - Do not overlap any NCCL kernel with an expert launch: that can stall, and can cross-GPU deadlock (section 5).
4. **Judge check:** a startup probe logs the transfer times and the memory deltas.
   - **"The transfer is the problem" = one-pair NCCL exchange > 0.15 ms**, or a KV pool smaller than the same build
     without lending by > 1 GB.

## 1. What `torch.distributed.all_to_all_single` with split lists does (V, torch 2.14)
- `ProcessGroupNCCL::all_to_all_single` (ProcessGroupNCCL.cpp:5385):
  - `check_gpu_single_tensor` on both tensors: CUDA, dense, contiguous;
  - `checkSplitSizes` (Utils.hpp:604): an empty list, or `world_size` non-negative entries summing to dim 0.
- **Any explicit split list takes the unequal path,** even if all entries are equal (`:5395`). Only "no lists" takes
  `all2all_single_equal_split` (which calls `ncclAlltoAll`).
  - wt-e's `warm_up` (sizes `[1]*8`) and `_ship` therefore both run the same path.
- **The unequal path** is `all2all_single_unequal_split` (nccl.cpp:796):
  - `ncclAllToAllv` is not compiled in;
  - `ncclGroupStart`, then for every r in 0..7 one `ncclSend(count_r)` and one `ncclRecv(count_r)`, then
    `ncclGroupEnd`. The result is one kernel on torch's NCCL stream, joined to the current stream by events.
  - `_nccl_should_send_recv` is always true (nccl.cpp:513). **Zero-byte sends and receives are issued to every peer,**
    because skipping them could deadlock. So the call is an 8-rank rendezvous even if only one pair moves data.
- **Equal split** in NCCL 2.30: `ncclAlltoAll` is converted into the same per-peer p2p tasks (enqueue.cc:3070), unless
  the copy-engine collective path applies (CTA policy ZERO plus registered symmetric windows; torch does not set
  that).

## 2. What NCCL 2.30.7 does with it on an 8-GPU NVSwitch node
| Item | Value | Source |
|---|---|---|
| Channels per peer, upper bound | `2 * NVLink-bw / per-link-bw` = 2 x 18 = 36, rounded to a power of 2 (64), then capped at `p2pnChannels` | V paths.cc:920-1000 |
| `p2pnChannels` | `pow2Up(min(comm->nChannels, NCCL_MAX_P2P_NCHANNELS = 64))` | V for the formula; nChannels on HGX H100/H200 is probably 16-32 (R, from memory and unverified: H100 logs print "32 p2p channels, 32 p2p channels per peer") |
| `NCCL_NCHANNELS_PER_PEER` | does not exist in 2.30; only `NCCL_NCHANNELS_PER_NET_PEER` (network peers) | V |
| Channels per op (`nChannelsMin`) | halved until `n * nRanks <= p2pnChannels`: **4 (P = 32) or 2 (P = 16)** for 8 ranks | V enqueue.cc:1143-1146 |
| Widening | doubled only while part > 32 x chunk = **16 MB** (chunk = `NCCL_P2P_NVL_CHUNKSIZE` = 512 KB), so 28.3 MB stays at 4 (or 2) | V enqueue.cc:916-926, init.cc:820 |
| Protocol | LL if bytes <= nChannels x 16 KB (`NCCL_P2P_LL_THRESHOLD`), else SIMPLE; the expert goes SIMPLE, zero-byte ops go LL on 1 channel | V enqueue.cc:932 |
| Data path | Hopper uses P2P **write** (read mode is SM80-only). The sender CTA streams 512 KB steps into the receiver's 8-step FIFO over NVLink; the receiver CTA copies FIFO to the destination. Not zero-copy for unregistered torch tensors | V paths.cc:417, p2p.cc |
| Warps | up to 20 warps (640 threads) per channel, split among the works a channel holds in a batch | V sendrecv.h:106-113 |
| Connection | runtime connect (default 1 with cuMem). The first op to a peer pre-connects **all P channels** of that peer | V init.cc:61, enqueue.cc:2651-2680 |
| Memory per (peer, channel) | receive: LL 512 KiB + LL128 4.69 MiB + SIMPLE 4 MiB, rounded to 2 MiB = 10 MiB; send: 2 MiB. **12 MiB** | V p2p.cc:405-491, init.cc:810-826 |

**Consequences:**
- **Per-pair speed is set by 2-4 CTAs.** No published sendrecv figure was found for H100/H200 at ~32 MB.
  - Estimate: 20-45 GB/s per SIMPLE channel CTA (E).
  - NCCL itself needs 16-32 channels to fill ~370 GB/s of NVLink with rings.
  - **This number is the main unknown. The probe in section 8 measures it.**
- **`warm_up()` connects all 7 peers:** 7 x P x 12 MiB, i.e. 1.3 GiB (P = 16) or 2.6 GiB (P = 32) per GPU.
  - It runs in `post_load_weights`, before KV sizing. So it does not crash, but it shrinks the KV pool.
  - Skipping the warm-up would be worse: lazy connection after KV sizing could run out of memory mid-serving.
  - The rebalancer's `batch_isend_irecv` uses the default group, a different communicator (E: torch `new_group`
    without resource sharing), so these buffers are not shared with it.

## 3. Time estimates (E unless marked)
Formula: transfer = 28.3 MB / (channels x per-channel GB/s) + fixed 20-30 us (eager launch, 16-op group, zero-byte
handshakes; R: published 4 x H100 nccl-tests small-message floor ~17-25 us eager).

| Case | P = 32 (4 channels per op) | P = 16 (2 channels per op) | Copy-engine pull (section 6b) |
|---|---|---|---|
| One pair | **0.18-0.38 ms** | **0.33-0.73 ms** | 0.08-0.14 ms |
| Four disjoint pairs | same as one pair: each GPU's port carries one stream far below 450 GB/s, and NVSwitch is non-blocking | same | same |
| One donor lending two (0.81 per layer, M) | same: different rounds use different channel bases | same | 0.13-0.15 ms each (shared donor egress, at most 450 GB/s) |
| Extra local copies in `_ship` | `torch.cat` on the donor plus 2 copies into scratch on the borrower: ~2 x 28.3 MB r+w, 25-40 us | same | none (pull straight into scratch) |
| On the critical path? | yes, on the main stream before the main call; plus the 8-rank rendezvous | yes | **no**: it overlaps the main expert call |

- The copy-engine number assumes ~200-370 GB/s for one peer `cudaMemcpyAsync` over NVLink4.
  - R: p2pBandwidthLatencyTest P2P-enabled unidirectional matrices on an 8-GPU NVLink system show 362-375 GB/s;
    the GPU model is not named.
- **Gain to compare against** (coordinator's measurement, H100 per-route cost): the slowest rank goes x0.858
  excluding the exchange. At 16K rows: 0.142 x 5.1 ms = **0.72 ms per layer**; 0.38 ms at 8.6K; 0.18 ms at 4K.
  - So with NCCL, lending breaks even at about T* = transfer / 44 ns per row: 4,100-8,600 rows (P = 32) or
    7,500-16,600 (P = 16).
  - With the copy-engine pull, the break-even is set only by the borrowed call's own cost.

## 4. Zero-size splits and empty tensors: legal (V)
- `checkSplitSizes` only requires non-negative entries summing to dim 0. An all-zero list with `new_empty(0)` passes
  (`sum = 0 = dim 0`), and an empty CUDA tensor is dense and contiguous.
- NCCL has accepted 0-byte send/recv since 2.12.10. Torch issues them on purpose (section 1); NCCL schedules each on
  1 channel with LL.
- `uint8` maps to ncclUint8, and the counts are size_t, so 28.3M is fine.
- **The catch is not legality but rendezvous.** A rank with no loan still enters a 16-op group and waits for all 7
  peers' zero-byte handshakes, so the exchange includes host skew from `read_counts` and `plan_loans`.

## 5. The persistent expert kernel versus transfers (V for the kernel, E for scheduling)
- **The kernel:** grid = SM count (132), one CTA per SM (large shared memory).
  - Cross-CTA spin waits (`nvfp4_experts.cuh:860-888`: the C_XBLK packing blocks released by every CTA's
    `red.release.gpu` at 950-963; C_XPREP; C_CNT1) need **all 132 CTAs resident** before any can finish.
  - Batch 43: a 640-thread NCCL CTA cannot share an SM with such a CTA.
- **NCCL send/recv on a side stream, concurrent with an expert launch:**
  - **If NCCL starts first,** it holds k SMs. The resident expert CTAs spin until NCCL ends, and NCCL ends only when
    the peer's matching kernel runs, which may itself be queued behind the peer's expert launch. One rank's experts
    then stall for a peer's launch (~0.3 ms per launch at 16K): a convoy.
  - **Deadlock is possible:**
    - GPU A has NCCL channels {1, 2} resident and needs B's {1, 2};
    - B has {3, 4} resident and needs A's {3, 4};
    - every other SM on both GPUs holds a spinning expert CTA whose siblings cannot be placed.
  - So **never run an NCCL kernel concurrently with a persistent expert launch.**
  - wt-e's placement (main stream, before the expert calls) is the safe NCCL placement. Its cost is full
    serialization.
- **Copy-engine `cudaMemcpyAsync` (peer to local):** it uses no SMs and no residency, so it can run beside any
  kernel.
  - It only shares HBM and NVLink bandwidth: 28 MB over ~0.1 ms is under 10% of HBM bandwidth, and the expert
    kernel at prefill is compute-heavy.
  - **This is the safe overlap.**
  - An SM-based peer-copy kernel would have the NCCL problem again.
- **Safe overlap recipe:**
  - pull on a side stream right after the plan, which can be before `sp_gather_shards` finishes;
  - the main expert call runs without waiting;
  - the borrowed call waits on the pull's event;
  - the next layer's pull waits on an event recorded after this layer's borrowed call (scratch reuse), or the scratch
    gets 2 slots.

## 6. Alternatives
**(a) All-gather of every lent expert** (8 x 28.3 MB = 226 MB):
- **Cost:** about 0.59 ms, scaled from the judge's 256 MiB in 0.671 ms (Batch 38, M-judge). It runs on ~32 CTAs, so it
  is SM-based and has the same section 5 constraint.
- **Verdict:** worse than either alternative.
- **Rig:** functional only. The rig's NCCL runs over sockets (per-rank `NCCL_HOSTID`, `NCCL_MAX_NCHANNELS=2`,
  `NCCL_BUFFSIZE=1M`), so no NCCL timing or memory from the rig transfers to the judge.

**(b) Peer-mapped static weights plus a copy-engine pull (recommended).**
- **Primitives already in the tree (V):**
  - `IPCManager` (`kernels/ops/communication/all_reduce.py:196`, `jit/csrc/distributed/ipc.cuh`) does
    `batch_get_handles(ptrs)` (`cuMemGetAddressRange` base plus offset, `cudaIpcGetMemHandle`) and
    `batch_open_handles` (`cudaIpcOpenMemHandle(..., cudaIpcMemLazyEnablePeerAccess)` in the caller's own device
    context, cached per handle);
  - custom AR v2 uses exactly this in `_register_graph_inputs_ipc` with `all_gather_object`;
  - `CudaRTLibrary` (`cuda_wrapper.py`) wraps cudart by ctypes; `cudaMemcpyAsync` is one more `Function` entry.
- **At load** (in `_replicate_expert_scales`, before KV sizing; VA only, no memory):
  - get handles for every lending layer's `experts_w13` / `experts_w2` data pointers;
  - `all_gather_object` on the CPU group, then open the 7 peers' handles;
  - keep `peer_w13[rank][layer]` / `peer_w2[rank][layer]` integer pointers.
- **Per loan on the borrower only:**
  - `cudaMemcpyAsync(scratch_w13_slot, peer_w13[donor][layer] + local * w13_stride, w13_bytes, cudaMemcpyDefault,
    pull_stream)`, and the same for w2;
  - record an event; the main stream waits on it before `_borrowed_outputs`.
  - Donors and ranks without a loan do nothing. There is no `torch.cat`, no incoming buffer and no scratch copy.
- **Why it is safe without donor synchronization:** the weights are static during a forward.
  - Online EPLB writes happen after the donor's forward. Every layer ends in a reduce-scatter that the donor cannot
    finish before the borrower contributes, and the borrower contributes only after its pull. So a donor's later
    main-stream writes are ordered after every pull.
  - Must hold: the rebalancer writes `experts_w13` / `experts_w2` **in place**. A rebind leaves stale peer pointers
    and gives silent wrong outputs. It also must not write on a stream unordered with the main stream.
- **Risks:**
  - If the weights are VMM-backed (`expandable_segments`), `cudaIpcGetMemHandle` fails. Use AR v2's VMM path
    (`is_vmm_pointer`, `VmmGraphInputManager`) or fall back to the NCCL path.
  - Handle count: ≤ 2 x 60 segments x 7 peers ≈ 840 opens, about 1-4 s of startup (E).
- **Rig:**
  - **Can test:** function (same-device IPC from another process works; the rig's forced custom AR does this);
    bit-exactness of borrowed outputs; and that a 28 MB copy-engine D2D copy on a side stream overlaps an expert
    call without stalling it (nsys: "Memcpy DtoD/PtoP" row beside the kernel; call time within noise).
  - **Cannot test:** NVLink speed. On the rig it is a local HBM copy.

**(c) Torch symmetric memory, `get_buffer(peer)` + `copy_`:**
- Same copy engine. A same-device contiguous `copy_` is a `cudaMemcpyAsync` DtoD, and the source is a peer-mapped
  VA.
- **Cost:** the expert weights must be allocated with `empty_strided_p2p` and rendezvoused at load (60 x 2 tensors),
  which changes the weight-loading path.
- **Judge works:** the startup log shows AR v2 with "symmetric_memory = 18.01 MB, multicast = True".
- **Rig:** refused (one shared device), so it is untestable there.
- **Verdict:** use it only if (b)'s IPC fails on the judge's allocator.

**(d) Keeping lent experts ready in advance:**
- **Reuse of the previous pass's loan** (per-layer cache of the last borrowed expert): on the recorded stream
  (M, `plan_repeat.py`, wt-e's rule), the same borrower gets the same expert from the same donor in **16.1%** of
  18,193 loans. The expert was lent to anyone in the previous pass in 38.2%.
  - A cache saves at most a sixth of transfers, for 1.7 GB (60 layers x 28.3 MB).
  - **Not worth it.**
- **Prefetching by a predicted plan** has the same 16-38% hit rates, plus a mismatch path. Not worth it.
- **Permanent replicas** cost 1.7 GB per replicated slot per rank. That is the rebalancer's / redundant experts'
  territory.
- **With (b) the transfer is already off the critical path,** so none of these is needed.
- Same run: loans per layer 3.77 (histogram 0:3, 1:23, 2:198, 3:1,204, 4:5,892 of 7,320); donors lending two
  0.81 per layer.

**If NCCL must stay** (fallback, E):
- Replace `all_to_all_single` with `batch_isend_irecv` on the involved pairs only. Send from `w13[local]` /
  `w2[local]` and receive straight into the scratch slots.
  - This drops the cat and the 2 copies (25-40 us) and the 8-rank rendezvous. Uninvolved ranks skip.
  - It is allowed after the communicator is initialized (R: torch docs on subset batched P2P).
- Keep it on the main stream before the main call.
- **Optional knob:** `NCCL_P2P_NVL_CHUNKSIZE=131072` makes 28.3 MB use 8 channels (part ≤ 4 MB).
  - It is global, read once per process, and lowers per-channel efficiency.
  - Confidence is low; probe it before using.

## 7. Recommendation
1. **Implement (b)**, about 60-100 lines:
   - handle exchange at load;
   - one `cudaMemcpyAsync` pair per borrowed loan on a pull stream;
   - an event before the borrowed call;
   - a scratch-reuse event.
   - Drop `warm_up()`'s NCCL exchange (no p2p buffers).
   - Keep the NCCL path as a fallback when the IPC handles fail.
2. **Validate on the rig** (after the GPU chain ends):
   - bit-exact borrowed outputs against the no-lending output (summation grouping aside);
   - nsys overlap of the pull with the main call;
   - main-call time unchanged within noise with the pull running.
3. **On the judge**, run the probe below in the same check as the lending experiment.

## 8. Judge check: what number says the transfer is the problem
**Startup probe** (once after the handle exchange or warm-up, all ranks, CUDA events, 5 warm-up + 20 timed reps,
median; < 1 s):
- (i) wt-e's exact exchange with one 28.3 MB pair (0 -> 1), all other splits zero;
- (ii) four disjoint pairs (0->1, 2->3, 4->5, 6->7);
- (iii) one donor lending two (0->1, 0->2);
- (iv) the all-zero exchange (rendezvous and fixed cost);
- (v) if (b) is in: one pull, four disjoint pulls, two pulls from one donor;
- `torch.cuda.mem_get_info()` before and after `warm_up()` and after the scratch allocation.
- Print one line per rank, e.g. `lending-probe a2a1=… a2a4=… a2a2from1=… a2a0=… ce1=… ce4=… ce2from1=…
  warmup_mem=… scratch_mem=…`.

**In serving** (lending passes only):
- event pairs around `_ship` (or the pull) and around the borrowed call;
- read lazily (`event.query()`) at the next pass;
- every 20 lending passes, log per rank: mean ms per layer for ship and borrowed call, loans per layer, and rows.

**Read it like this (H200, per layer):**
| Reading | Meaning | Action |
|---|---|---|
| a2a1 <= 0.10 ms | NCCL is CTA-fast enough. Transfer costs ≤ 14% of the 16K gain | keep NCCL if (b) is not ready; T* ≈ 2,300 rows |
| 0.10 < a2a1 <= 0.15 ms | transfer eats 14-21% of the 16K gain and 26-39% of the 8.6K gain | (b) next; floor lending at T* = a2a1 / 44 ns |
| **a2a1 > 0.15 ms** | **the transfer is the problem**: ≥ 21% of the 16K gain, ≥ 40% at 8.6K | ship (b) before scoring; meanwhile lend only at ≥ 16K rows |
| a2a4 or a2a2from1 > 1.3 x a2a1 | contention between pairs (not expected) | lower the per-donor cap to 1 |
| a2a0 > 0.05 ms | rendezvous / host skew dominates | `batch_isend_irecv` on involved pairs, or (b) |
| `warmup_mem` ≥ 1 GiB | p2p buffers as predicted (P = warmup_mem / 84 MiB) | (b) removes it; otherwise count it against KV |
| ce1 > 0.2 ms or the main call slows > 3% while pulling | copy engine slower or contending more than assumed | still off the critical path if ce1 < the main call; check nsys |

- Also compare the KV pool tokens in the startup log against the same build without lending.
- **Predicted drop:** 0.9 GB scratch + 1.3-2.6 GiB p2p buffers.

## Noticed while reading `_ship` (for job 3, not a review)
- **Scratch size:** `_scratch` allocates `torch.empty(w13_shape)` / `w2_shape` at the **full 32-expert table size,
  about 0.9 GB per GPU** (one shared scratch, before KV sizing). Only slot 0 is used.
  - The kernel's contract is 32 local experts (`local_start .. +31`, fp32 `[32]` scales).
  - Check whether it reads only the slots the ids touch. If so, a 1-slot table (or 2 for double-buffered pulls) would
    save ~0.85 GB.
- **Startup order:** `warm_up()` runs in `post_load_weights`, before KV sizing, so its p2p buffers are charged to KV
  (section 2).

## Files
- **This file.**
- **`plan_repeat.py` + `plan_repeat.log`:** CPU, recorded routes; wt-e's plan rule copied. Loans per layer, donors
  lending two, repeat rates.
- **`ext_torch/`, `ext_nccl/v2307/`:** fetched sources (torch 2.14, NCCL v2.30.7-1), read-only references.
