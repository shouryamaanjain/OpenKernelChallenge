# Batch 68 job 0: audit of the hung scored run of patch-U (da9466028bf6407c)

CPU-only reading of snap-U1 against snap-M1 / snap-N1 (the last trees through a full ladder), and of snap-V7 / W4 / W5 / V6.

Confidence labels:
- **V**: verified in code or data.
- **M**: measured or derived from the judge's numbers.
- **E**: estimate.
- **I**: inference.

## 0. Verdict

**No concrete defect found** (I).
- **Collectives:** I found no rank-dependent branch around a collective in U1's new code. The new host waits all sit behind collectives that every rank issues in the same order.
- **Lending kernels:** the new lending kernels (mask, count + pack, histogram) contain no GPU spin-wait.
- **Expert kernel:** U1's expert kernel equals N1's byte for byte (`diff` = 0), and N1 differs from M1 only cosmetically. So the kernel that hung, if it was a kernel, ran in M's full ladder too, but on different inputs.

**What this audit can and cannot settle:**
- It narrows the hang in time and lists the waits.
- It corrects the batch-shape reading in two places (§2).
- It ranks the suspects (§4).
- It cannot replace a judge check at 4 and 16 users.

## 1. Timeline, ladder and watchdog

**Facts (V):**
- **Watchdog = 300 s.** The judge's launch args (`/api/v1/serving`, `launch.args`, saved copy `/tmp/okcweb/serving.json`) contain no `--watchdog-timeout`, and none of our flags set it. The default is 300 s (`srt/arg_groups/fields/device.py:66-69`).
- **The hard watchdog dumps stacks, but we never see them.** It calls `pyspy_dump_schedulers()` before exiting (`srt/utils/watchdog.py`, `_watchdog_once`), so any dump sits in the server log tail. The judge does not return that tail: our `.startup.log` is cut at the first request.
- **Ladder** (same JSON):

  | Users | Reps | Conversations per slot |
  |---|---|---|
  | 1 | 3 | 2 |
  | 4 | 3 | 2 |
  | 16 | 3 | 2 |
  | 32 | 1 | 1 |

  That is 10 slots, not 12. Checks: 1 and 4 users × 3 reps, 16 and 32 users × 1 rep.
- **Run order is not recorded.** No saved JSON has per-rep timestamps, and the okc binary's strings say nothing about order.
- **Times:**
  - ready at 03:35:25;
  - `finished_at` 03:47:40, i.e. 735 s after ready;
  - with a 300 s watchdog, the hang began **at most 435 s after ready** (earlier if the teardown took time).

**Slot lengths (E).** These come from M's scored run 724b81b5: 1,513 s of serving and per-rung e2e rates. The shape is 13 turns × 220 output tokens. Two models bracket the per-slot lengths:

| Model | 1 user | 4 users | 16 users | 32 users |
|---|---|---|---|---|
| Proportional (e2e × 1.76) | 42 s | 97 s | 285 s | 245 s |
| Fixed 65 s overhead per slot | 89 s | 120 s | 227 s | 204 s |

**Where the hang start falls:**
- **Run load by load:**
  - the 1-user rung ends at 126 to 267 s;
  - the 4-user rung runs to 417 to 627 s;
  - so the hang began in the **4-user rung**, or at the very start of the 16-user rung.
- **Run rep by rep:** rep 1 at 1, 4 and 16 users ends at 424 to 436 s, so the hang began at the **end of 16-user rep 1 or the start of the 32-user slot**.

In both orders the 1-user rung almost certainly completed. This is consistent with the rig's clean judge-shaped 1-user rung.

## 2. The batch-shape reading against the code

**Row bands of a prefill pass** (sum of extend tokens; judge flags `--chunked-prefill-size 16384`, ours `cuda-graph-max-bs-prefill=2048`):

| Rows (real) | U1 path (V) | New in U1 vs M/N (V) | V7 path (V) |
|---|---|---|---|
| ≤ 2,048 | prefill CUDA graph, replicated; experts: `full` (≤ 1,024) or `route_rows` | JIT RMSNorm | same; experts use V7's one-launch `route_rows` layout above 1,024; no RMSNorm |
| 2,049-4,095 | eager, replicated; `route_rows`; NCCL all-reduce (> 16 MB custom-AR cap) | JIT RMSNorm | same, with V7's layout and combine |
| 4,096-8,191 | SP, `_sp_parts` = 1; padding to **32** (`_padding_multiple` = tp × 4 because `pipelined_row_bytes` is set, U1 `models/muse_spark.py:1470`); routes and inputs through `sp_gather_shards`; o_proj all-to-all with 1 part (`outgoing` is a **view of x**, `layers/layernorm_sp.py:468-473`) | padding 32, gather_shards, all-to-all, RMSNorm | SP, 1 part, padding to 8; **lending from 5,120** (`_SP_LENDING_MIN_TOKENS = 5120`, V7 `models/muse_spark.py:134`) |
| 8,192-16,383 | SP, **2 parts** (8,192 rows × 16,384 B = exactly 2 × 64 MiB, `_sp_parts` L181-192): qkv / RS sub-collectives on the high-priority side stream; **lending v1** (floor 8,192 padded rows, U1 L135); all-to-all with 2 parts | pipelining, lending, all-to-all | SP, 1 part, lending v2 |
| 16,384 | SP, **4 parts**, lending, all-to-all | same | SP, 1 part, lending v2 |

**Decode** (8 draft tokens per request, `--speculative-num-draft-tokens 8`, all graph-replayed up to 32 requests):

| Requests | Rows | Expert build | Verify attention |
|---|---|---|---|
| 1 | 8 | `rows8` | — |
| 2-4 | 16-32 | `rows32` (A_PATH_ONLY + MPASS + EARLYARR) | `lean8` cluster plan at 1-4 requests, chosen by an occupancy query |
| 5+ | 40-256 | `full` | — |

- **U1 decode:** U1's decode path equals M's except for the JIT RMSNorm (`verify_attention` and qk-norm diffs are keyword-only) (V).
- **V7 decode:** V7 changes the expert kernel's combine for every build, including `rows8` / `rows32`: post-norm weights in registers, a new staging layout, `route_z`, and `has_sent8` (V).
  - `has_sent8` is the same predicate as the old `has_sent4 | has_sent4`. I checked the SWAR test exhaustively per 16-bit half: 0 mismatches against "any half == 0xFFFF".
  - `to_bf16` still maps a real 0xFFFF to 0x7FFF, so the sentinel retry loop cannot hang on a legitimate value.
  - So this part is hang-neutral (V).

**Corrections to the reading.**

1. **"Lending and the sub-collectives only see passes of 8,192+ rows, which the 32-user checks exercise heavily."**
   - True for U1's thresholds, but the checks mostly hit exactly **16,384 rows (4 parts)**.
   - **Revised after R1 (`b68/r1/`).** The simulated ladder (E) puts about 12 passes in the **2-part band (8,161-16,383)** per 32-user check, so it is not rare there. The 16-user rung gives about 25 per slot, or about 75 over its three slots.
   - **The band that is load-specific is the eager replicated 2,049-4,095 band:** about 24 passes per slot and about 73 over the **4-user rung**, against about 0 in a 32-user check.
   - The rig's 4-user rung agrees (10 of 28 passes, all mixed).
   - In that band U1's only new code is the JIT RMSNorm (plus mem-fraction 0.78). V7's new code there is the one-launch route-row layout and the combine (every pass of 1,025-4,095 rows is a `route_rows` call).
2. **For V7 specifically:**
   - lending starts at **5,120**, so V7 lends in the 4,096-8,191 band, the one the coordinator singled out;
   - V7 has no pipelined parts (parts = 1 always, padding to 8) and no all-to-all.
3. **"The JIT RMSNorm runs in all of them": true for U1 and absent from V7** (V).

## 3. Every place a rank can block (U1, with V7 noted)

**Host waits:**

| # | Wait | Where | Blocks forever only if | V7 |
|---|---|---|---|---|
| H1 | `read_counts`: `.cpu()` on the readback stream after the `ready` event | U1 lending L151-154 | this rank's routes all-gather never completes, i.e. another rank never issues it | same (L172-175) |
| H2 | `torch.bincount` on CUDA: hidden device-to-host syncs (min / max) on the **main** stream | U1 lending L145 | as H1; they wait for all prior main work | **removed** (JIT `route_histogram`, no sync) |
| H3 | torch PG collectives (blocking, return at once on torch 2.14); the scheduler's own CPU collectives | — | a peer stops issuing | same |

**GPU stream waits:**

| # | Wait | Where | Blocks forever only if | V7 |
|---|---|---|---|---|
| G1 | `main.wait_event(arrived)` before the borrowed call | U1 L318 | the IPC pull copy never completes. A peer-mapped read has no dependency, so not expected | L337 |
| G2 | the pull waits `released` (the previous borrowed call) | U1 L230 | as above (no dependency) | the pull waits the **main** stream (L253), so it starts after the input all-gather |
| G3 | the readback waits `ready` | — | — | same |
| G4 | side-stream sub-collectives | `_gather_matmul_into` L398-423 (main waits each arrival event), `_matmul_reduce_scatter_into` L426-448 (ends with `main.wait_stream(side)`) | **never with another collective of the group in flight** (V): every main-stream collective is issued after the join | not selected |

**NCCL on the main stream:**
- routes all-gather, input all-gather and reduce-scatter (all SP trees);
- all-to-all (U and the W line).
- **N1.** In eager mode `GroupCoordinator._all_to_all_single` uses `torch.distributed.all_to_all_single` on the same device group as the other eager collectives (pynccl is disabled outside capture; `distributed/parallel_state.py:1203-1209`) (V). So one communicator, issued in program order.
- **N2.** The parts = 1 view input is not a hazard: x is contiguous and output and input do not alias (V).

**GPU spin loops (all trees, persistent expert kernel):**
- **K1:** per-expert m-tile counter polls (counter sets alternate by call parity).
- **K2:** route-row packing-block release.
- **K3:** combine sentinel polls (`has_sent4` / `has_sent8`).
- **K4:** W2 inter-row sentinel polls.
- **Parity assumptions** (V; U1 L1849/1958, V7 L1902/2011): every participating launch uses the same `gridDim.x` (the host passes the SM count to all builds) and strict stream order between calls.
- **Exits** (V): the only early return is an empty route-row launch, which is excluded from the count by design; every other CTA reaches the `C_GEN` add.
- **How these hang:**
  - a producing CTA is not resident because another kernel holds SMs **and** that kernel waits on something behind the expert kernel;
  - the layout and the kernel disagree on which routes are local (a combine waits on a row nobody writes);
  - a call overlaps another call that shares the scratch.
- **What I checked:**
  - **Locality (V):** masked ids (-1) and borrowed ids (0 / 1 with `local_start` 0) are "not local" / "local" consistently in U1 and V7 (unsigned range tests; V7 prevr clamp L1001-1005).
  - **No overlap (I):** no two expert calls overlap. Lending's extra call and the decode graphs run on the main / forward stream.
  - **No NCCL alongside (V):** no NCCL kernel is in flight on another stream while the expert kernel runs. The side stream is joined before the input gather. The pull, HiCache copies and readback are finite copy kernels.
- **Rig limit:** the rig cannot test co-residency at all (4 ranks share one GPU; see the TP8-on-one-GPU capture hang in the Nov 14 notes).

**Other waits:**
- **C1. Custom all-reduce (IPC flag spins)** in graphs and small eager passes: unchanged since M.
- **D1. Process death outside Python:** an illegal address in any kernel would surface as a Python CUDA error at the next sync (a traceback), unless torch's NCCL watchdog aborts the process first ("died outside Python"; the peers then hang until the sglang watchdog fires). The judge's notes allow this: "hung, was killed, or a process died outside Python".
  - **Lending pack (V):** the pack kernel guards `slot < num_slots` in U1 and V7.
    - In U1, `num_slots = counts[expert]`, which is at least the taken rows.
    - In V7, `num_slots = sum(loan.routes)`. These are exact counts from the same `row % 8` rule over the same gathered int32 ids that the pack uses, and rows holding both experts share one slot.
    - So the pack cannot write out of bounds.
  - **`index_add_`:** its rows are distinct taken rows plus distinct padding rows.

**Rank-dependent branches around collectives: none found** (V). The decisions are:
- `runs_sp(num_tokens)`;
- `_sp_parts(padded)`;
- `_pipelines` (static);
- `lends` / `_sp_pass_lends` (shape);
- `o_proj_full_weight` (set on all ranks at load);
- `is_current_stream_capturing`;
- `plan_loans` on the all-gathered counts (identical bytes on every rank).

The `borrowed` / `lent` branches contain no collective.

## 4. Suspects ranked by fit to "passes 32-user checks, hangs about 7 min into a scored run"

**The base rate.** The lending trees have about 36 minutes of judge serving between them:
- S2 check: 12 min, clean;
- U check: 12 min, clean;
- U scored: hung after about 7 min.

The M / N trees have hours, all clean. One hang in about 36 minutes of lending traffic cannot separate "load-specific" from "rare per-pass race" (I).

| Rank | Suspect | Fit, and why | Off switch | In U1 / W4 / W5 / V6 / V7 |
|---|---|---|---|---|
| 1 | **The U-only 2-part band:** lending v1 + 2-part side-stream sub-collectives + 2-part all-to-all, in mixed passes of 8,192-16,383 rows. Rare at 32 users (§2 correction 1), common at 4 / 16 users. | Medium-low. It fits the timeline (4- or 16-user rung), but I found no mechanism. A new **combination** first exercised there: three new streams of work (pull, high-priority collective stream, readback) plus a host sync in one pass. | `--layernorm-sp-lend-experts` off (flag); no pipelining (code: drop `pipelined_row_bytes=`); `--layernorm-sp-replicate-o-proj` off (flag). | Pipelining: U1 only (W3 too). The all-to-all is in W4 / W5 (1 part only). Lending: all five (v2 in W4 / W5 / V6 / V7). |
| 2 | **mem-fraction-static 0.78** (U's first scored run at 0.78; M / S2 / R ran 0.73). Eager activations and NCCL runtime-connect buffers allocate on top of a larger static pool. An allocation failing inside NCCL's proxy can hang a collective without a Python exception. | Low-medium. Global, first time in a ladder, and fits "no traceback". But a 32-user check of the same flags passed, and the low loads use no more memory. | Flag. | Whatever flags the candidate uses (U's conf). |
| 3 | **Lending v2 in the 4,096-8,191 band** (V7 / W4 / W5 / V6: floor 5,120). This is the band the coordinator singled out, and the 32-user checks see it least. | Not a U1 suspect. For V7 it is the largest **load-specific** new surface. | `--layernorm-sp-lend-experts` off. | All v2 trees. |
| 4 | **The expert kernel's cross-call protocol under new call mixes** (counter-set parity, sentinel restore across copies, combine sentinel polls). U1 feeds it masked ids and borrowed calls of arbitrary M. V7 changes the combine for **all builds** (decode at 1-4 requests included) and the route-row layout for every pass above 1,024 rows. | U1: low (the kernel is unchanged, and the inputs were exercised at 32 users). V7: medium as a **surface**; no defect seen (the sentinel predicate is identical, locality consistent). | None (code). | V7 / W3-W5 / V6 carry the layout and combine changes. |
| 5 | **Infrastructure:** node n-jm6ivorpl4s77pryw35ktai2hy (it passed check ebd2054a on Nov 14). A single no-traceback hang is also what a link or GPU fault looks like. | Low-medium; cannot be excluded. | — | — |
| 6 | **JIT RMSNorm** (PDL in graphs, one CTA per row, compile per hidden size and weight flag at first use; every instantiation compiles at warm-up). | Low. PDL cannot starve a primary grid: dependents launch only after every primary CTA triggered or exited. | Code. | U1, W3, W4, V6; not in W5 / V7. |
| 7 | **/generate contract elision** (API process only; cannot stall the scheduler). | Very low. | Code. | U1, W3, W4, V6; not in W5 / V7. |

**What W4 / V6 still contain:**
- **W4 removes pipelining.** It keeps the all-to-all (1 part), lending v2, the layout and combine changes, RMSNorm and the contract check.
- **V6 removes pipelining and the all-to-all.** It keeps lending v2, the layout and combine changes, RMSNorm and the contract check.
- **V7 keeps only suspects 3 and 4** (and 2 and 5 depending on flags and node).

**Lending v2 against v1:**

| Effect | v2 change |
|---|---|
| Removes | the hidden bincount syncs (H2); the `released` bookkeeping (the pull now waits for the main stream, so it no longer runs beside the input all-gather) |
| Adds | the 5,120 floor; up to 4 lent experts per donor and 2 borrowed per borrower in one call; up to 8 loans; an early routes gather issued before the pre-expert projection, behind a second `main.wait_stream(side)` (V7 L1016-1022) |

## 5. What the rig would hide (timing and placement)

- **Co-residency of the persistent grids.**
  - On the judge each rank owns a GPU, and any other resident kernel (the pull if it runs as an SM copy, HiCache transfer kernels, side-stream NCCL) delays some of the expert kernel's CTAs while the resident ones spin.
  - On the rig, four ranks share one GPU and the grids cannot be co-resident at all.
- **NCCL transport.**
  - The judge uses NVLink P2P / NVLS with runtime connect (buffers allocated at a collective's first algorithm / size).
  - The rig uses the network (socket) transport.
  - So the all-to-all's channel setup, NVLS and protocol changes by message size are judge-only behaviour.
- **The pull.** The judge reads a peer's memory over NVLink (copy engine or SM copy; the driver chooses); the rig does a same-GPU SM copy.
- **Rank count.**
  - `plan_loans` at 8 ranks plans up to 4 loans in v1 (8 in v2); 4 ranks gives other plans.
  - The 0.78 pool on a 141 GB GPU is not the rig's memory picture.

## 6. Rig recipes (no concrete defect, so these discriminate rather than reproduce)

- **R1. Pass-size histogram per load.** From the existing rig judge-shape runs (`rig/logs/shape-snap-*`), and a 16- and 32-user-shaped run, histogram the scheduler's "Prefill batch ... #new-token" lines into the bands of §2. This decides which bands are load-specific; it costs no GPU if the logs exist.
- **R2. Band soak at 4 ranks.**
  - U1: a 30-minute driver of mixed passes fixed in **8,192-16,383 rows** (2 parts), lending forced (`RIG_LEND_MIN_ROUTES` shim), with decode at 1-4 requests between passes.
  - V7: the same in **5,120-8,191 rows**.
  - A hang that needs the band shows up here. One that needs NVLink or co-residency will not.
- **R3. Single-process kernel-sequence fuzzer.** This is the only rig test that targets the GPU-side protocol (suspect 4) independent of NCCL and of co-residency.
  - Drive `muse_spark_nvfp4_experts` with random call sequences: `rows8` / `rows32` / `full` / `route_rows` M values; masked ids (-1); borrowed calls (ids 0 / 1, `local_start` 0, padding slots all -1); zero-local-route calls.
  - Use one scratch, on one stream.
  - After each call, poll `cudaStreamQuery` with a timeout of about 2 s (a hang is a timeout, not an exception), and compare against the reference op.
  - Run millions of calls per hour on the H100 with the real kernel (it needs no peers).
- **R4. On the judge, load-by-load checks discriminate.** Checks at 4 and 16 users, then 32, is the right test.
  - Its blind spot is rarity: a check runs one 16-user rep against the scored run's three, and three 4-user reps match three.
  - A rare per-pass hang can still pass all three checks.

## 7. Bottom line for Nov 17

- **What V7 still carries:**
  - lending v2 (incl. the 4,096-8,191 band);
  - the one-launch layout;
  - the combine changes in all builds;
  - plus whatever the flags add.
- **What V7 sheds:** pipelining, the all-to-all, the RMSNorm and the contract rider. Those cover suspects 1, 6 and 7 for U1's specific code.
- **If the 4- or 16-user check of V7 hangs:**
  - the next split is lending off with the same tree (a flag; it isolates suspect 3);
  - after that, N + the layout alone (suspect 4).

## 8. R1 results (added after the coordinator's update; `b68/r1/r1_bands.py`, `r1_sim.py`, `r1_sim.out`)

**Rig logs** (TP0 "Prefill batch" lines, split by rung).

Rig shapes:
- rung c1: 1 conversation, first turn 74,160;
- rung c4: 4 conversations of 1 each, first turns 30,000 (U1) / 24,000 (V7);
- `RIG_LEND_MIN_ROUTES=1` (forced loans).

| Tree / rung | ≤ 2,048 | 2,049-4,095 | 4,096-8,160 (U1) / 4,096-5,112 (V7) | 8,161-16,383 (U1 2-part) | 16,384 (U1) / ≥ 5,113 (V7, lending v2) |
|---|---|---|---|---|---|
| U1 c1 (17 passes) | 12 | 0 | 0 | 1 | 4 |
| U1 c4 (28) | 12 (3 mixed) | **10 (all mixed)** | 0 | 1 | 5 |
| V7 c1 (17) | 12 | 0 | 0 | — | 5 |
| V7 c4 (24) | 6 | **13 (all mixed)** | 0 | — | 5 |

c16 logs: not there yet. Rerun `r1_bands.py shape-snap-*-c16` when they appear.

**Simulated judge ladder (E).** Two conversations per slot at 1, 4 and 16 users, one at 32 users; first turns uniform
60-88K; later turns 973 new tokens; prefill-first chunking at 16,384; decode step fitted to M's decode p50. Eight seeds;
passes per slot:

| Users | ≤ 2,048 | 2,049-4,095 | 4,096-8,160 | 8,161-16,383 | 16,384 | V7 lending (≥ 5,113) |
|---|---|---|---|---|---|---|
| 1 | 24.0 | 0.5 | 0.6 | 0.9 | 8.0 | 9.2 |
| 4 | 0.1 | **24.2** | 0.4 | 1.2 | 35.2 | 36.9 |
| 16 | 0.2 | 0.1 | 0.6 | **25.0** | 143.8 | 169.2 |
| 32 | 0.1 | 0.0 | 0.4 | 12.5 | 156.2 | 169.1 |

The simulated slot lengths are shorter than the real ones, so the counts are relative, not absolute.

**Reading:**
- **4-user rung:** eager replicated passes of 2,049-4,095 rows. About 73 per rung against about 0 in a 32-user check.
- **16-user rung:** the U1 2-part band. About 75 per rung against about 12 in a 32-user check.
- **4,096-8,191 band:** under 1 per slot at every load. It is not where either rung differs.
- **V7:** lending runs in essentially every SP pass at 4, 16 and 32 users.
- **Implication for the ranking:**
  - With the hang in the 4-user rung (load-by-load order), the suspect is whatever is new in eager replicated
    `route_rows` calls and small decode. For U1 that is only the JIT RMSNorm and mem-fraction 0.78. For V7 it is the
    layout and combine changes.
  - With the hang in the 16-user rung (rep-by-rep order), suspect 1 (U's 2-part band) moves up.

So the Nov 17 4-user check of V7 tests V7's largest new surface in its most load-specific band, and the fuzzer (R3) is
the rig's way to stress the same code without NCCL.
