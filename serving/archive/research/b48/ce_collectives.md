# Batch 48 job 3: copy-engine (CE) SP collectives

**Labels:**
- V = verified in source (NCCL v2.30.7-1 `src/ce_coll.cc` in `b48/ext_nccl/`; snap-S1 / sglang tree);
- R = published / secondary;
- E = estimate.

## Answer first
- **The idea is sound, and the gain comes from overlap, not bytes.**
  - A CE copy uses no SMs, so it can run beside the persistent expert kernel. NCCL kernels can't do that (they stall
    it), and NCCL slows cuBLAS x1.2-1.85.
  - Raw speed is about the same as NCCL: both are NVLink-bound at about 370-450 GB/s.
- **Do not use NCCL's own CE collectives on the judge.**
  - NCCL 2.30 has them: AllGather / AlltoAll / Scatter / Gather on copy engines, with CTA policy ZERO and registered
    symmetric windows (V).
  - sglang's PyNccl already exposes both `cta_policy` and `ncclCommWindowRegister` (V).
  - But the in-tree user (`mem_cache/page_interleave_pool.py:108-111`) requires **NCCL ≥ 2.31.2**: "NCCL 2.31.2 fixes
    internal CE synchronization buffer initialization and the two-rank multicast-team setup race (upstream commit
    430afbc)". The judge has 2.30.7.
  - Hand-roll the same protocol instead, on our own zeroed flags. NCCL's protocol is: a local `cuStreamWriteValue32`
    of a sequence number, 4-byte `cudaMemcpyAsync` flag copies to the peers, then `cuStreamBatchMemOp` wait-value-EQ
    on the local flags. No SMs anywhere (`ce_coll.cc:133-230`).
- **Best first step: the expert-input all-gather as 7 CE pulls, overlapped with an expert call on the rank's own
  shard.**
  - The expert op is called twice: own-shard rows first, then the rest with the own rows' routes masked.
  - No kernel change.
  - Expected **-0.45..-0.55 ms per MoE layer per 16K chunk**. That is about -30 ms per chunk, first wave -4..-5 s,
    **+3..+3.5% tok/s** (E).
- **The expert-output reduce-scatter as pulls + local sum** (your suggested first step) **gains little on its own.**
  - After the slowest rank finishes, its 7 outgoing pieces (7 x 32 MiB) must still leave through its NVLink egress:
    ≥ 0.5 ms against NCCL's 0.67.
  - It pays (-0.35..-0.4 ms) only when the expert op signals per launch, so peers can pull finished rows early.
    Do it second.
- **The full design** (both MoE collectives): about -0.8..-0.9 ms per MoE layer per 16K chunk, +5..+5.7% tok/s (E).
- **The attention-side collectives** (R's pipelined NCCL) are a third step: removing the GEMM slowdown is maybe
  -0.3..-0.6 ms per layer (E, speculative).

## a. Copy-engine numbers (published / source)
| Item | Value | Source |
|---|---|---|
| One peer `cudaMemcpyAsync` over NVLink4 | 362-375 GB/s unidirectional | R: p2pBandwidthLatencyTest matrix, 8-GPU NVLink system, model not named (Batch 45) |
| CE vs SM collectives | CE AllGather peaks above SM: 780 vs 620 GB/s on 8 x Blackwell, "CE-initiated NVLink transactions using larger transaction widths" | R: NVIDIA NCCL 2.28 blog |
| Ingress limit, 7 pulls into one GPU | about 450 GB/s per direction (NVLink4, 900 GB/s bidirectional) | R (spec) |
| Copy-engine assignment | "the CUDA driver assigns copy engines to different directions (H2D, D2H, and P2P)"; D2D within a GPU runs as a kernel | R: NVIDIA staff, forum (Apr 2026) |
| Several P2P copies on different streams | not documented. They likely share the P2P engine (a forum thread reports queued peer copies stalling others; page not readable). One copy already reaches about 370 GB/s, so **the aggregate is about 370-450 GB/s either way**; serialization only orders arrivals (about 0.08 ms per 32 MiB shard) | R + E |
| Batched submission | NCCL submits per-peer CE copies with `cudaMemcpyBatchAsync` (CUDA ≥ 12.8). It falls back to per-op `cudaMemcpyAsync` under graph capture or the legacy stream | V `ce_coll.cc:359-470` |
| Small copies as signals | NCCL writes 4-byte flags to peers with `cudaMemcpyAsync` and waits with stream memops. The driver uses an inline front-end path for small copies (R). A flag copy can queue behind a large copy on the same engine, so expect up to one shard copy of delay | V + R |
| `asyncEngineCount` on H100 | 3 per a user report. Physical engines behind the logical P2P one: not published | R |

## b. How much can be hidden: per MoE layer, 16K rows, slowest rank, judge, S era
**Inputs (E):**
- router + pre-expert norm 0.2 ms; routes gather 0.03;
- expert-input AG 0.67 (256 MiB, your figure);
- experts 3.7 (about 4.5 x 0.83 with lending);
- expert-output RS 0.67; residual 0.05.

**Today:**
`[norm+router 0.20][routes AG 0.03][input AG 0.67][experts 3.70][RS 0.67][res 0.05]` = **5.32 ms**

**Step 1: input AG as pulls, split call:**
```
[norm+router 0.20][routes AG 0.03][signal][call A: own shard 0.46 + 0.05 fixed]--------[call B: rest 3.24 + 0.05][RS 0.67][res]
                                          [7 CE pulls into the gathered buffer, about 0.5-0.6 ms]-^ B waits for the last arrival (~0.05-0.1)
```
- = 4.80-4.87 ms: **-0.45..-0.52 ms**.
- Lending's borrowed call runs after B, unchanged.
- The two calls compute each row with the same kernel and routes, so per-row outputs should be bit-identical to one
  call. Test that first on the rig.

**Step 2: RS as pulls + local sum, with per-launch "rows done" signals from the expert op:**
- The route-row build keeps a token's routes in one launch (`_LAUNCH_FILL_ROWS`), so a launch's rows are final
  when it ends.
- Peers pull those rows' pieces during the next launch.
- After the slowest rank's last launch, only its last launch's pieces remain (75-112 MiB out of its egress,
  0.19-0.28 ms), plus an fp32 sum of 8 x 32 MiB (about 0.07 ms).
- -> about 0.3 ms instead of 0.67: **-0.35..-0.4 ms**.
- Without per-launch signals the tail is about 0.55-0.65 ms: -0.0..-0.1 ms.

**Both:** about **4.4-4.5 ms**, -0.8..-0.9 ms per MoE layer.
- x 60 = -48..-54 ms per 16K chunk (about -8.5..-9.5% of S's ~0.57 s chunk).
- First wave -7..-7.8 s; **+5..+5.7% tok/s** (E).
- Later-turn SP batches (6.1K rows) gain proportionally, about -0.7 s.

**Attention side (R today: NCCL qkv AG + o_proj RS, pipelined on side streams):**
- CE transfers per sub-block would remove the NCCL CTAs' GEMM slowdown (x1.2-1.85 while co-running).
- -0.3..-0.6 ms per layer (E, speculative); needs R's pipeline restructured.
- Third.

**What a per-launch wait needs:**
- Today the launcher loops over `table.num_launches` inside one C++ call (nvfp4_experts_launch.cuh:173-185); the
  Python op calls it once.
- For step 1, two separate op calls suffice. Call A gets `hidden_states[own rows]` / `topk_ids[own rows]` (views).
  Call B gets all rows, with own rows' ids masked to -1 (the existing mask kernel pattern), so its layout skips
  them.
  - Its output then holds zeros in own rows, so `partial = B + scatter(A)` (one add over S rows).
- For step 2, the launcher must record an event (or write a "rows done" flag with `cuStreamWriteValue32`) after
  each launch: about 5 lines in the C++ loop, plus an events / flags argument.

## c. Correctness hazards and what the protocol must guarantee
1. **Never put an SM-based wait or copy beside the persistent expert kernel.**
   - Torch symmetric memory's `wait_signal` and NCCL barriers are kernels. A spinning CTA blocks the 132-CTA
     residency that the kernel's spin waits need: a stall, and a cross-GPU deadlock risk (Batch 45, section 5).
   - Waits must be stream memops (`cuStreamWaitValue32` via cuda-python, as NCCL does), and copies must be peer
     copies.
   - **On the rig, same-GPU copies ARE kernels.** So the rig's timing says nothing, and it may even stall there.
2. **Ordering (release / acquire):**
   - The producer's ready flag must follow the shard's data in its stream. NCCL's pattern: the kernel that writes
     the shard, then `cuStreamWriteValue32` of the sequence number into a local word, then a 4-byte peer copy of
     that word into each consumer's flag slot. Stream order puts the flag after the data.
   - The consumer's pull stream does `cuStreamWaitValue32(flag[p] >= seq)` (GEQ, not EQ, so a late waiter never
     misses), then the pull, then an event for the main stream.
3. **Buffer reuse across layers and forwards:**
   - Use a ring of 2 exchange slots per rank, plus a "consumed" flag per (slot, consumer), written by the consumer
     after its pull.
   - The producer's stream waits for all 7 consumed flags of a slot (≥ that slot's previous sequence) before
     writing it again.
   - Sequence numbers are monotonic per rank (never reset). Every rank advances them identically because SP passes
     run in lockstep and every MoE layer of an SP pass does the exchange.
   - A forward that does not use SP never advances them.
4. **CUDA graphs:**
   - SP runs eager at ≥ 4,096 rows, and prefill graphs stop at 2,048 rows, so no graph contains the protocol.
   - Graph replays between eager passes neither advance nor read the flags.
   - If SP ever runs inside graphs (Batch 36's idea), the sequence number must come from a device counter, as NCCL
     does with GRAPH_SYNC_VALUE.
5. **Decode:** untouched. Decode never uses SP or these buffers.
6. **Failure mode:** a rank that dies or skips a layer leaves its peers waiting on a stream memop forever. That is a
   hang with no NCCL watchdog.
   - Mitigation: a host-side watchdog on an event per forward (e.g. 60 s), then abort the process. Same exposure as
     NCCL's CE path.
7. **Memory:**
   - 2 slots x (256 MiB input + 256 MiB output) = 1 GiB per rank of IPC-exported, persistent buffers, allocated at
     load (before KV sizing).
   - Today's transient AG output / partial come from the caching allocator, so the net cost is about +0.5 GiB of KV
     if the exchange slots ARE those tensors (the norm writes into the slot; the expert op gets `out=` the output
     slot).
   - 0.5 GiB is about 3% of the full-KV pool.
8. **Lending interplay:** none beyond ordering.
   - The plan comes from the routes gather (separate, early).
   - Donor masks apply to call B (and A).
   - The borrower's pull and the AG pulls share its NVLink ingress (28 MB vs 224 MB).
9. **Numerics:**
   - AG pulls are copies, so bit-identical.
   - The local RS sum (fp32 over 8 partials, rounded once) differs from NCCL's ring order, which rounds at each step.
     It is not bit-identical to today, it is more accurate, and the KL gate should not notice (E).

## d. Rig versus judge
| Question | Rig (4 ranks on one H100) | Judge only |
|---|---|---|
| Protocol function: flags, sequence ring, consumed flags, multi-layer and multi-forward, decode graphs interleaved | yes (stream memops and IPC on one device both work) | |
| Bit-identity: split call (A + B) vs one call; AG pulls vs NCCL gather | yes | |
| RS local sum vs NCCL | yes (difference within the expected rounding) | KL / agreement gates |
| Overlap: the expert kernel's time unchanged while pulls run | **no**: same-GPU copies are SM kernels and will stall it | yes (one check: the expert section time per layer) |
| CE bandwidth with 7 concurrent pulls, flag latency behind data copies | no | yes |
| Hang behaviour with a slow rank | partly (inject a sleep before one rank's signal) | |

## e. Smallest first step worth a judge check
**Step 1 (input AG as pulls + split call), behind a flag, on top of S if S passes.**
- Build:
  - an exchange buffer ring for the expert input (IPC handles exchanged at load, like `prepare`);
  - a cuda-python stream-memop helper (write / wait value, plus the 4-byte peer flag copy);
  - 7 pull streams with events;
  - the two-call split with the own-row mask;
  - consumed flags.
- Rig: protocol soak, bit-identity of the split call, and the mismatch tests above.
- **Judge readout:** TTFT first and tok/s against S from the same night.
  - Expected: TTFT first -3.5..-4.5 s, tok/s +3..+3.5%.
  - If TTFT first moves less than 1 s: the pulls are not overlapping (the CE assumption failed, or flags queue
    behind the data).
  - A crash or hang at the first SP pass: the protocol.
- **Why not RS first:** the reduce-scatter's tail is set by the slowest rank's egress, 224 MiB after it finishes.
  Pulls only beat NCCL there once the expert op exposes per-launch completion (step 2).

## What is different from the closed "NCCL-free / multicast SP collectives" item
That item (Batch 1 E1-3; Batch 19 verdict "multicast AG / pull RS do not beat NCCL ring on bytes, swap verdict
-4..+6% per 16K chunk") compared SM-based multicast / pull kernels with NCCL on raw speed. Both are NVLink-bound,
so there was no clear win, and multicast could not be exercised on one GPU.

Now:
1. **Copy engines use no SMs.** The gain is overlap with the persistent expert kernel, which nothing SM-based can
   share SMs with. It is not bandwidth.
2. **Lending will have exercised the exact plumbing on the judge:** IPC-mapped peer tables, peer `cudaMemcpyAsync`
   on side streams, events into the main stream.
3. **The overlap structure exists:** route-row launches are in row order, a token's routes stay in one launch, and
   the op can be split by rows without a kernel change.
4. **NCCL's own CE protocol** shows the barrier-free signaling is pure stream memops plus 4-byte copies. We copy its
   design, not its code.
   - Its CE collectives themselves stay out until NCCL ≥ 2.31.2 is on the judge.
