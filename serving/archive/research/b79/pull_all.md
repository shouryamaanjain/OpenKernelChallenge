# Batch 79 job C: the pulled form for the other SP exchanges (design note; no code in any tree)

**Labels:** R = read in snap-CE3 (`mm.py` = `models/muse_spark.py`, `sp.py` = `layers/layernorm_sp.py`,
`lend.py` = `layers/muse_spark/muse_spark_expert_lending.py`, `op.py` = `kernels/ops/moe/muse_spark_nvfp4_experts.py`);
M = measured (named); E = estimate.

## Verdict

**Do not build "pull everything" for this track.**
- Only the qkv gather has compute that consumes the transfer block by block. The other three exchanges either feed one
  monolithic kernel (expert input), or are bound by the slowest rank's egress whatever the protocol (expert output),
  or are small (o_proj all-to-all).
- Estimated gain per 16K layer-chunk:
  - expert-input gather ≈ 0;
  - expert-output reduce-scatter 0.02-0.2 ms;
  - o_proj all-to-all 0.05-0.08 ms.

  Together ≲ 0.25 ms of ~9-10 ms (≲ 2.5%), for 7-12 KB of patch against ~7.5 KB left under 400,000. The GPU-side
  protocol is the riskiest part.

**The one case that changes this:** the judge's load lines (once re-emitted late, `review_ce3.md` finding 1) show
NCCL's 32 MiB-per-rank collectives far below the link rate, for example the all-gather at < 250 GB/s busbw. The twin
leaves 1.2-1.6 ms per layer unexplained (RESEARCH_LOG Nov 16 13:05), and slow NCCL is one candidate.
- In that case build the cheap form first: the pulled expert-output reduce-scatter and expert-input gather on CE3's
  host-ordered mechanism (outbox + 1-element fence + `released`). About 3 KB, no GPU protocol.

## 1. Code sites and data flow (R; 16,384-row chunk, 8 ranks, 2,048-row shards)

| Exchange | Site | Each rank needs from each peer | Bytes in per rank | Producer of the sent tensor | Outbox candidate | Must stay a copy |
|---|---|---|---|---|---|---|
| Routes gather | `mm.py:1127` `sp_gather_shards(cat(scores, ids))` | its 2,048 x 16 x 4 B | 7 x 128 KiB | router on the shard | tiny; leave on NCCL (merging it into the expert gather was closed Nov 16) | — |
| Expert-input gather | `mm.py:1158` `expert_input = sp_gather_shards(expert_input)` | its shard [2,048, 4,096] bf16 | 7 x 16 MiB = 112 MiB | `pre_expert_proj` GEMM + `pre_expert_norm` on the shard (`mm.py:677-713`) | yes: the norm can write its shard straight into a persistent outbox (16 MiB per rank), saving the local copy CE3 makes | the pulled blocks into the gathered [16,384, 4,096] input: the kernel reads one contiguous tensor |
| Expert-output reduce-scatter | `mm.py:1188` `sp_reduce_scatter(partial)` | the peer's partial rows of MY shard [2,048, 4,096] bf16 | 7 x 16 MiB = 112 MiB, then a sum of 8 blocks | the expert kernel: `op.py:324` allocates `out = torch.empty_like(hidden_states)` and passes it as an operand (`:337`); lending adds borrowed rows in place, `partial.index_add_` (`lend.py:351`) | yes, with a small op change: an `out=` keyword in `muse_spark_nvfp4_experts` and `run_experts`, so the kernel and the `index_add_` write a persistent 128 MiB outbox (no kernel change: `out` already is an operand) | the 7 pulled blocks + own block, summed in a fixed order (fp32 accumulate, one small kernel: 128 MiB of local reads ≈ 40 us) |
| Replicated o_proj all-to-all | `mm.py:592-593` -> `sp.py:557-573` / `:533-549` (`tp_group.all_to_all_single` at `:544`, GEMM `:549`) | the peer's [2,048, 1,024] head outputs for MY rows | 7 x 4 MiB = 28 MiB | `_fused_o_norm_gate` (`mm.py:591`) | yes (32 MiB outbox) or a copy | the pulled K-blocks; one GEMM over K = 8,192 (one GEMM keeps the numbers; a K-split GEMM per arriving block would change them) |

**Persistent memory:** 16 + 128 + 32 MiB = +176 MiB per rank. The partial is transient today; it would become static.
That is within the ~0.8 GB slack of the Nov 18 / 19 rule.

## 2. A GPU-side ordering protocol without NCCL

**Why it would be needed:** CE3's fence is an all-rank collective. With it, nobody may read until every rank has
written. To overlap the slowest rank's compute with the other ranks' transfers (section 3), the pulls need
point-to-point readiness.

**The protocol:**
- **State:** per channel c and rank r, two monotonic 64-bit counters in r's memory, IPC-mapped by every peer:
  `sent[c]`, and `read[c][peer]` written by the peers.
- **Every use u of channel c** (the same u on every rank; a host-side per-channel counter, incremented by every rank in
  the same order, as `released` is):
  1. **Writer, before writing:** wait until `read[c][p] >= u - 1` for every peer p. That means everyone finished
     reading use u - 1.
  2. **Writer:** produce the data (kernel / copy) on the main stream, then post `sent[c] = u` in stream order with
     system-scope release.
  3. **Reader, per peer k, on its pull stream:** wait until peer k's `sent[c] >= u` (a remote acquire load over
     NVLink), copy peer k's block, then post `read[c][me] = u` into peer k's memory (a remote store).
  4. **Reader's main stream:** waits for the copy events, as CE3 does.

**How to wait without taking an SM (the important design choice):**
- **The persistent expert kernel fills every SM.** It uses 384 threads x 168 registers = 64,512 of the 65,536
  registers, 209 KB of shared memory, 1 CTA per SM. A spinning wait kernel on a pull stream cannot be resident beside
  it, unless it fits exactly in the last 1,024 registers, which is fragile.
- So a spin kernel would not run until the expert kernel ends, which is exactly when it was needed (section 3). This
  is not a deadlock, because the expert kernel never waits for it, but it is no overlap.
- **Use CUDA stream memory operations instead:** `cuStreamWaitValue64` (flag `CU_STREAM_WAIT_VALUE_GEQ`) and
  `cuStreamWriteValue64` (default flags include a memory barrier). They block or post in the stream's front end with
  no kernel.
- They work on device memory, including peer memory mapped with `cudaIpcMemLazyEnablePeerAccess`. I have not verified
  them on IPC-mapped peer memory on Hopper (E): that is the first thing to test.

**Kernel sketch (fallback, add-jit-kernel conventions; only if stream memory ops are unavailable):**
```cpp
// python/sglang/kernels/jit/csrc/muse_spark/pull_sync.cuh  (sketch, not in any tree)
#include <sgl_kernel/utils.cuh>
namespace sglang {
namespace details {
/// \brief One thread: wait until *flag >= target (acquire, system scope), trap after `limit_ns`.
__global__ void wait_geq_kernel(const uint64_t* __restrict__ flag, uint64_t target, uint64_t limit_ns,
                                uint32_t* __restrict__ timed_out) {
  uint64_t t0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (;;) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(flag) : "memory");
    if (v >= target) return;
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (t - t0 > limit_ns) { *timed_out = 1; __threadfence_system(); __trap(); }
    __nanosleep(256);
  }
}
/// \brief One thread: *flag = value after this stream's earlier work (release, system scope).
__global__ void post_kernel(uint64_t* __restrict__ flag, uint64_t value) {
  __threadfence_system();
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(flag), "l"(value) : "memory");
}
}  // namespace details
}  // namespace sglang
```
Host wrappers would use `host::LaunchKernel(1, 1, stream)` and `CHECK_HOST` on the pointers. The time limit is a
Python constant passed in (tuning policy stays in Python).

**Trying to break it:**

| Case | What happens | Answer |
|---|---|---|
| Deadlock: a wait that needs an SM held by a kernel waiting on it | Possible with spin kernels and the persistent expert kernel (above) | Stream memory ops (no SM). With kernels: never let a main-stream kernel depend on a pull-stream wait; the main stream waits only on copy events |
| A rank falls back (NCCL) while the others pull | Its peers wait for `sent` forever (or for `read` acknowledgements that never come) | The fallback decision must be rank-symmetric, as CE3's `released` is. Any asymmetric condition, for example a per-rank memory check, is a hang |
| Sequence divergence (a rank skips or repeats a use) | Waits on u that never comes, or reads data of u - 1 that satisfies `>= u - 1` | One host counter per channel, advanced at the same call on every rank; log u with each fallback |
| Capture / replay | Stream memory ops can be captured as graph nodes, but replay would reuse the captured u | Keep CE3's rule: refuse while capturing, and replay uses NCCL. The counters do not advance on replay, on every rank alike |
| The first forward | All counters 0, u starts at 1, and `read >= 0` holds | Fine |
| A forward that ends between a write and its reads | Cannot happen without an exception: every write's reads are in the same op | If the process dies, peers wait forever: see the hung peer |
| Visibility of a peer's counter | A plain load may hit L1 | `ld.acquire.sys` or `ld.volatile` plus a system fence; `cuStreamWaitValue` polls memory |
| Visibility of fresh data to a peer's copy engine | Data written by a kernel sits in the owner's L2 / HBM | Release ordering: kernel boundary + `__threadfence_system()` before `st.release.sys`, or `cuStreamWriteValue64` with its default barrier. The peer's copy starts after its wait (stream order) and reads through NVLink from the owner's L2, which is coherent |
| A hung or dead peer | Waits never end. No NCCL op is pending, so NCCL's watchdog sees nothing; the server hangs until the judge's timeout (as U's scored run did) | A bounded wait that traps (with a flag in host-mapped memory for the reason) turns a silent hang into a crash with a log. `cuStreamWaitValue` has no timeout, so it needs a host watchdog thread that aborts the process when a copy event is not reached within N s |

## 3. What each pulled exchange gains (twin numbers, RESEARCH_LOG Nov 16 13:05; E)

**Twin, per layer of a 16K chunk, without lending:** expert kernel slowest 4.53 / mean 2.94 ms. The 128 MiB
reduce-scatter and all-gather run ~0.33 ms each at 350 GB/s busbw (7/8 x 128 MiB per rank). With lending the slowest is
~3.6 ms.

### Expert-output reduce-scatter
- **Who waits for whom:** every rank's output shard needs the slowest rank s's partial. s's partial exists only when
  s's kernel ends.
- **Pulled, with per-peer readiness (section 2):** s pulls the fast ranks' blocks of its own shard while it still
  computes. That takes no SMs, but HBM and power on the critical rank (copy_engine.md: +5..+20% on overlapped kernels).
  After s ends, the 7 other ranks pull s's block of their shard: 7 x 16 MiB out of s ≈ 0.3 ms at s's egress.
- **NCCL's ring:** also ~0.32 ms after s arrives, with every link busy both ways.
- **So the tail is about the same (~0.3 ms):** the slowest rank's egress of 7/8 of its partial is on the critical path
  in any scheme where its partial appears only at its end. **Gain ≈ NCCL's fixed costs, ~0.02-0.05 ms**, minus any
  slowdown of s while it pulls.
- **To shorten the tail**, s's partial would have to appear progressively. The combine (the last ~150-226 us of a
  launch) would emit tokens shard-major and post a `sent` per shard block. Peers would then pull s's blocks while s
  combines the rest: tail ~0.1-0.15 ms, **gain ~0.15-0.2 ms per layer-chunk**. That needs a combine reorder and per-block
  posts inside the expert kernel (kernel change, re-validation).
- **With CE3's all-rank fence** (no per-peer readiness) there is no imbalance gain at all: the fence waits for s.

### Expert-input gather
- The kernel takes one contiguous gathered input in one launch, so the pulled gather (7 x 16 MiB ≈ 0.33 ms at
  ~343 GB/s) has nothing to overlap with. It costs the same as NCCL's 0.33 ms.
- **Splitting the launch by "local rows first"** would give a first launch over the rank's own 2,048 rows' routes
  (~1/8 of its work, 0.37-0.45 ms) during the pulls, then the rest. Costs with the one-launch route-row layout:
  - a second launch re-streams a partial pass of every expert, ~200 us per extra full launch (route-rows v2
    measurements);
  - the first launch's passes are thin (~64 routes per local expert, narrow stages at 1.35x the tensor floor);
  - the layout kernels run twice.
- **Net about 0 or a loss.** Not worth it.

### Replicated o_proj all-to-all
- 7 x 4 MiB in per rank. 4 MiB copy-engine copies run at ~66% of the link, ~14 us each, ~0.1 ms in all.
- A K-split GEMM per arriving block could overlap ~0.08 ms of it, but it would change the numerics: bf16 accumulation
  between blocks, or an fp32 output buffer plus a cast.
- **Gain ≲ 0.05-0.08 ms.**

## 4. Patch bytes and build order (budget: ~7.5 KB under 400,000; ~17 KB under 409,600)

| Piece | Bytes (E) | Gain per layer-chunk (E) |
|---|---|---|
| a. Generalize CE3's outbox (channels, per-channel sizes, the sum kernel call) | 1.5-2.5 KB Python | — |
| b. `out=` in `muse_spark_nvfp4_experts` + `run_experts` (no kernel change) | 0.5-0.8 KB | — |
| c. Pulled expert-output reduce-scatter on CE3's fence (a + b + an fp32 sum of 8 blocks: one small JIT kernel or `torch.stack(...).float().sum(0)`) | +0.5-1 KB | ≈ 0.02-0.05 ms (NCCL's fixed costs), fp32 sum |
| d. Pulled expert-input gather on CE3's fence (a + the norm writing into the outbox) | +0.3-0.6 KB | ≈ 0 |
| e. GPU-side protocol: stream-memory-op wrapper (JIT, ~1.5 KB) or wait / post kernels (~2.5 KB) + Python glue (~1.5 KB) + watchdog | 3-4.5 KB | enables f |
| f. Shard-major combine + per-block posts in the expert kernel | 1.5-3 KB CUDA | 0.15-0.2 ms (with e) |
| g. o_proj all-to-all pulled + K-split GEMM | 1-1.5 KB | 0.05-0.08 ms, numerics change |

**Order, only if the judge's late SP-collectives line shows NCCL clearly below the link:**
1. c (+ a, b);
2. d;
3. measure;
4. e + f only after the track.

g is not worth its numerics change. Everything a-g is about 9-14 KB, over the 400,000 budget and inside 409,600 only
without other growth.

**Tests on the rig, for any of them:**
- the CE3-style pair (within rounding) with a wrong-peer negative control;
- the `RIG_PULL_LAG_*` stress switches (`research/b78/review_pull.md`);
- for e, a killed-peer test that must trap within the limit, not hang.
