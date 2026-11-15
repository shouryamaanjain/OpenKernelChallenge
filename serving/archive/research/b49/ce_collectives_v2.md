# Batch 49 job 3: copy-engine SP collectives, corrected sizes and the "outbox" variant

**Labels:**
- V = source / log;
- E = estimate.

Batch 48's timeline used 256 MiB (0.67 ms) for the MoE collectives. They carry `expert_hidden_size` = 4,096-wide
bf16 rows: **128 MiB per 16,384 rows, about 0.35 ms each** on the judge. Only the attention-side gathers / scatters
are 8,192 wide (256 MiB).

## Corrected per-MoE-layer timeline (16,384 rows, slowest rank, judge, S-era; E)
**Inputs:**
- norm + router 0.20 ms; routes all-gather 0.03;
- expert-input all-gather **0.35**;
- experts 3.70 (with lending);
- expert-output reduce-scatter **0.35**; residual 0.05.

**Today:** `[0.20][0.03][AG 0.35][experts 3.70][RS 0.35][0.05]` = **4.68 ms**.

**Step 1: input AG as CE pulls, expert op split into own shard + rest:**
- 7 x 16 MiB = 112 MiB into one GPU at 370-450 GB/s: 0.25-0.30 ms.
- Call A (own shard, 1/8 of the rows) takes about 0.46 ms, so the pulls are fully hidden behind it.
- Cost: the second call's fixed part, plus the own-row mask pass: about 0.05-0.10 ms.
- **Saving 0.25-0.30 ms per layer.** x 60 MoE layers = 15-18 ms per 16K chunk (about 2.6-3.2% of S's ~0.57 s chunk).
- First wave -2.2..-2.6 s: **+1.5..+1.9% tok/s** (E).

**Step 2: output RS as pulls + local fp32 sum:**
- **With per-launch "rows done" signals:**
  - the tail after the slowest rank is its last launch's pieces (37-56 MiB through its egress, 0.09-0.15 ms) plus
    the sum (8 x 16 MiB, about 0.04 ms): about 0.13-0.19 ms against 0.35;
  - **saving 0.16-0.22 ms per layer, +1.1..+1.4%** (E).
- **Without them:** 112 MiB still leaves the slowest rank after it finishes (0.25-0.3 ms) + 0.04. **About 0.0-0.05 ms;
  not worth doing.**

**Attention side (8,192 wide, 256 MiB, qkv AG + o_proj RS about 0.67 ms each, pipelined with NCCL in R):**
- CE transfers per sub-block remove the NCCL CTAs' x1.2-1.85 GEMM slowdown and hide more of the transfer.
- -0.3..-0.6 ms per layer x 62 is about 19-37 ms per chunk: **+2..+4%**.
- E, speculative: R's remaining exposed share is not measured.

## The "outbox" variant (no hand-rolled flags): is the ordering airtight?
**Design:**
- Each rank writes its expert-input shard into a persistent IPC-mapped outbox on its main stream, **before** the
  existing routes all-gather.
- That NCCL all-gather is the barrier. After it, side streams pull the 7 peer shards.
- Call A runs on the own shard; call B waits on the pull events.
- The next overwrite of an outbox (next layer or forward) comes after this layer's reduce-scatter on that rank.

### 1. "When the routes AG completes on rank r, every peer p has finished its outbox write." Holds (V/E)
- In eager mode, torch's ProcessGroupNCCL runs the collective on its internal NCCL stream, which first waits on an
  event recorded on p's current stream at the call. So p's NCCL kernel cannot start before p's outbox write (a
  kernel or copy on p's main stream) has completed.
- r's all-gather output contains p's chunk. So p's NCCL kernel ran and sent it, directly or relayed around the ring.
- A completed kernel's writes are in p's L2 / HBM. Peer reads of p's memory are served by p's L2, so they see them.
- NCCL's programmatic dependent launch (PDL) does not apply: the dependency crosses streams through an event.

### 2. "r's pulls start after that completion." Holds
- The default synchronous `all_gather_into_tensor` makes r's current stream wait on the NCCL work.
- The pull streams wait on an event recorded on r's main stream after the call.

### 3. "p's next outbox overwrite comes after every peer finished pulling." Holds
- r's call B waits on r's pull events, and r's reduce-scatter is issued after call B.
- p's reduce-scatter result needs r's contribution, so r's RS kernel had started, and r's pulls were complete.
- p's next outbox write is on p's main stream after p's RS completed (the synchronous collective).
- **So one outbox buffer per rank is enough: no ring, no consumed flags.**
- Across forwards the same argument applies: the last SP layer's RS fences the next SP forward's first write.
  Non-SP forwards (graphs, decode) in between touch nothing.

### What breaks it (each is a rule for the implementation)
1. Any of the three collectives made asynchronous without a wait: `async_op=True`, or a backend that returns before
   the stream joins.
2. The outbox written on a stream other than main, without an event into main before the routes AG.
3. **The routes AG or the RS replaced by something that is not a full collective on every rank.**
   - Examples: a CE reduce-scatter (step 2), pipelining the MoE RS into pieces, skipping the routes gather on some
     path.
   - Then the fence must become explicit. Step 2 itself removes fence 3: the partials outbox needs its own barrier,
     and the input outbox loses its overwrite fence unless the next layer's routes AG still orders it.
   - Check: r pulls p's partials before r's next routes AG, so that collective fences the next partial write.
     Workable, but think it through again for step 2.
4. A rank taking a different SP path in some layer, e.g. a per-rank decision. Today every SP decision is global (row
   counts, plan from gathered counts). Keep it that way.
5. Graph capture of SP forwards (not today). The argument still holds inside a graph, but PyNccl / registration
   changes the backend; re-check.
6. Lending: the borrower's 28 MB pull shares ingress with the 112 MiB of shard pulls. Ordering is unaffected.
- **A dead rank hangs the routes AG or RS: an NCCL watchdog timeout, not a silent stream-memop hang.** This is
  better than hand-rolled flags.

**Memory:**
- Input outbox: shard rows x 4,096 x 2 B = 16 MiB per rank at 16K rows (allocated at the maximum SP pass,
  chunked_prefill_size), IPC-exported at load.
- The gathered inbox is today's AG output, so it needs no extra buffer if it is persistent.
- **About +16-144 MiB per rank.**

## Ranking
| Step | Gain (E) | Work | Risk | Verdict |
|---|---|---|---|---|
| **1. MoE input AG -> outbox + pulls + split call** | **+1.5..+1.9%** | moderate: about 150-250 lines; reuses `prepare`'s IPC exchange; split call with the own-row mask; 7 pull streams with events; no kernel change | low: NCCL fences, copy-only data path (bit-identical), split-call bit-identity provable on the rig | **build and check** (after S2 shows the IPC pull works) |
| 2. MoE output RS -> pulls + local sum, with per-launch signals | +1.1..+1.4% (about 0 without signals) | moderate-high: launcher change for per-launch completion, a partials outbox, an explicit fence (see 3 above) | moderate: new fences; summation order differs from NCCL (not bit-identical; KL gate) | after step 1 |
| 3. Attention-side CE (qkv AG / o_proj RS per sub-block) | +2..+4% (speculative) | high: rework R's pipeline around outboxes | moderate-high | research next; biggest prize |

**Rig vs judge:**
- **The rig checks:** the outbox fences (inject a delay before one rank's outbox write; the result must not change),
  bit-identity of A + B against one call, and multi-layer / multi-forward reuse with decode graphs in between.
- **Only the judge shows:** the overlap. The rig's same-GPU copies are SM kernels and will stall the persistent
  kernel there (Batch 48).
