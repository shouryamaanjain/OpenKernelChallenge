# Audit of patch-V9 (dea3a4e9…, 388,136 B) + flags, for a scored run

**VERDICT: GO WITH RISKS.** I found no BLOCKER: no rule break, no deterministic hang or crash, and no reachable memory overrun. The top risk is that nobody knows what hung patch-U, and V9 keeps U's lending machinery.

Scope: I read all 8,813 lines of `patch-V9.diff` (37 files), checked the context in `snap-V9/` and stock `sglang/` (the 11 new files in snap-V9 match the patch byte for byte), and compared against patch-M (96756318, which completed a full four-load scored run, judge 724b81b5) and patch-U (68e39869, which hung, judge da946602). This was static reading plus CPU-only scripts. Nothing ran on the GPU.

Flags audited: `swa-full-tokens-ratio=0.15 hicache-size=80 enable-layernorm-sp cuda-graph-max-bs-prefill=2048 mem-fraction-static=0.73 min-free-slots-delay=12 layernorm-sp-lend-experts`. With these flags:
- SP runs only for EXTEND forwards of 4,096 rows or more (`_SP_GATHERED_EXPERTS_MIN_TOKENS`, muse_spark.py:130). These are always eager, because prefill graphs stop at 2,048 rows.
- Lending runs only for SP forwards of 5,120 rows or more (muse_spark.py:134).
- `pipelined_row_bytes` is 0, so the sub-block / side-stream collective code in layernorm_sp.py is dormant: `_sp_parts` is always 1 and `_pipelines` is always False.
- EPLB/swap code is off.
- **There is no tokenization cache in V9.** No tokenizer file is in the diff, so there was nothing to audit there.

---

## Findings, most severe first

### R1 — RISK, area 3 (hang): nobody has explained patch-U's scored-run hang, and V9 keeps the lending machinery U introduced
- **Where:**
  - `srt/layers/muse_spark/muse_spark_expert_lending.py:172-175`: `read_counts` blocks the host on a side-stream `.cpu()` once per MoE layer of every lending pass.
  - `:246-263`: `_pull` copies peer weights through CUDA IPC on its own stream.
  - `:340-349`: borrowers alone run pack + an extra expert-kernel call + `index_add_`.
  - `srt/models/muse_spark.py:1166-1228`: the call sites.
- **What V9 changed after U:**
  - `CUDA_MODULE_LOADING=EAGER` via `setdefault` whenever `--enable-layernorm-sp` is set (`srt/entrypoints/engine.py:1926`).
  - Load-time warm-ups: both routing-kernel CTA shapes, qk-norm Triton specializations, and NCCL all-gather / reduce-scatter / all-reduce at 2 KB and 32 MB (`layernorm_sp.py:317-335`, `muse_spark.py:1975-2011`).
  - U's JIT RMSNorm was removed.
  - Lending v2: up to 2 borrowed experts per rank, and `num_slots` is now exact.
- **Rank agreement (checked by reading):**
  - Every rank enters the same collectives in the same order. The lending decision (`_sp_pass_lends`) depends only on the padded row count, the config and capture state, all identical on every rank.
  - The loan plan is computed in integers from all-gathered routing, which is bitwise identical on every rank, so every rank derives the same plan.
  - Lending itself contains no collective. The pull is a one-sided read of static weights.
  - The host block in `read_counts` waits only on the rank's own GPU. Every rank issues its route all-gather before blocking, so there is no circular wait.
  - The persistent expert kernel spins only on other CTAs of the same launch. It runs on the main stream, which NCCL cannot overlap (ProcessGroupNCCL serialises against the current stream on both sides), so I found no cross-rank deadlock path.
- **Why it is still a risk:**
  - U also passed a check (32 users) and then hung about 7 minutes into its scored run. The cause was never reproduced, and the leading hypothesis (lazy kernel loading) is unconfirmed.
  - Stock Triton kernels that eager passes of 2,049–16,384 rows reach in specializations other than the warmed qk-norm ones are still compiled and loaded the first time they appear, during serving. That is the same class of event the hypothesis blames.
  - Evidence in V9's favour:
    - (a) V9 passed the 4-user check. The author places U's hang in the 4-user rung, and U was never checked at 4 users.
    - (b) Patch-M has the same eager-SP structure with lazy loading but no lending, and it completed all four loads.
  - Net effect: the residual risk is concentrated in lending, and I cannot clear it by reading.
- **Scenario if it bites:** the scheduler watchdog fires with no traceback, as in da946602, and the run is lost.

### R2 — RISK, area 5 (memory): nothing bounds the caching allocator's growth over a four-load run; my estimate leaves about 8–10 GB of margin
- **Mechanism:** eager SP passes of up to 16,384 rows allocate transient tensors sized by row count; lending adds variable-size transients on borrowers. Torch keeps freed blocks cached, and nothing in V9 bounds reserved memory (PL5p added such a bound; V9 has none).
- **Arithmetic from the judge's own numbers** (V9 checks; 1 GB = 10⁹ B as the judge prints):
  - At startup V9 has 31.90 GB (4-user check) / 31.07 GB (16-user check) free, against stock's 20.68 GB. So V9 starts 11.2 / 10.4 GB below stock, before any dynamic growth.
  - The checks measured −10.3 and −8.6 GB against stock. So eager activations added only about 0.9 GB (4 users) and 1.8 GB (16 users) over stock's dynamic use.
  - To be flagged (+2 GB), V9 would need about 12.4 GB of dynamic growth, roughly 7× what the 16-user check shows.
  - Patch-M (same 16,384-row eager passes, no lending) measured −9.3 over a full four-load run against −9.4 in a 32-user check: no full-run growth at this pass size.
  - The +13.5 GB of the PL5 sibling came from 32,768-row passes (twice the tensor sizes) plus pipelined pull buffers. Even its check already showed about 11.8 GB of dynamic growth, against V9's 1.8.
- **Estimate:** V9's full-run peak is about −6 to −8 GB against stock, flagged only if dynamic growth more than about 5× what any 16K-pass run has shown.
- **What this rests on:** the judge measures the peak per GPU against stock's peak (inferred from the JSON); V9's 32-user peak is close to its 16-user one (not measured); and lending transients stay in the hundreds of MB (`index_select` / `outputs` are at most `num_slots × 8 KB`).

### R3 — RISK (low), area 3: paths that only the 32-user rung exercises with real data
- **Paths:**
  - The verify CUDA graph at 32 requests: expert-kernel "full" build at 256 tokens; verify-attention plan for 32 requests (the sliding-layer cluster size is the first of 12/6/3 that fits); `gemm_ag` at m=256 on SM90.
  - These ran only during startup warm-up and capture, with dummy data, and in no V9 judge run.
- **Mitigation:**
  - `verify_attention.cuh` is byte-identical to patch-M's, which completed a 32-user rung.
  - The verify-attention and `gemm_ag` Python files differ from M's only cosmetically.
  - The expert kernel's token-build path changed from M only in the combine staging layout and the scratch-size constant, both shared by every load.
- **Scenario if it bites:** a device fault in the 32-user rung crashes the run.

### R4 — RISK (low), area 3: the DFlash fc gatherer's first build is lazy and can fall back silently on one rank
- **Where:** `srt/models/dflash.py:778-797` (new caller) → stock `MultimemAllGatherer._build`.
- **What happens:** the first eager call allocates the symmetric buffer (`symm_mem.empty(16384 × 4096 bf16)` = 134,217,728 B) and runs `rendezvous`, a collective. `_build` catches every exception and returns None, after which that rank uses NCCL all-gather while its peers use multimem.
- **Scenario:** an OOM or exception in `_build` on some ranks only → mismatched collectives → hang. Low probability with about 30 GB free. Stock's logits gatherer has the same design.
- The draft fc output only affects drafting, so its numerics cannot change greedy outputs. This is a hang risk only.

### N1 — NOTE (long-running servers only), areas 3/4: the expert kernel's generation-counter parity breaks after the counter wraps
- **Where:** `nvfp4_experts.cuh:1902` (read), `:2011` (`S.cpar = gen / gridDim.x & 1`), `:2091` (+1 per CTA exit).
- **What happens:**
  - The counter is u32 and grows by 132 per call (grid = SM count, the same for every build; empty route-row launches return before reading or incrementing it).
  - The first wrap (after 32,537,632 calls) still alternates the parity. After it, `gen ≡ 128 (mod 132)`, so once 4 or more CTAs of a call have exited before the last CTA reads `gen`, the CTAs of one call disagree on the counter set and scratch copy.
  - Result: unrestored sentinels or skipped pool units → silently wrong results or a spin-wait hang.
- **Not reachable in the judged run:**
  - About 62 calls per verify step. The judge reports 372 tok/s/user at 1 user with acceptance 4.1, which is about 90 steps/s, or 5.6k calls/s.
  - That gives at most about 8M calls in about 1,400 s of serving, versus 32.5M needed.
- This is an upstream-review defect, not a judged-run defect.

### N2 — NOTE, area 1 (lossless): only summation-order and approximate-intrinsic differences; no downcast, skipped work or reuse of stale data found
- **Expert kernel** (`nvfp4_experts*.cuh`):
  - NVFP4 is decoded exactly.
  - BF16 rounding points mirror Marlin: `rb(rb(acc)*gs)` at `:1172-1188`, bf16 intermediate, bf16 z.
  - fp32 accumulation everywhere.
  - Differences from stock:
    - K is split over 8 warps with 2 accumulators on the A path; the W path runs wgmma over the full K. The path depends on how many rows the expert gets in the launch.
    - The combine computes `topw * rsqrt(Σ/HD + 1e-8)` and then multiplies by `z*pw`; stock's Triton finalize computes `(y*rsqrt)*s`.
    - SwiGLU uses `__expf`.
  - The sentinel 0xFFFF can never be produced: every inter/z store goes through `to_bf16`, which maps 0xFFFF to 0x7FFF. The `sent_bits` test is exact.
- **Lending:**
  - Every route is computed exactly once. The donor's mask (`row%8 < split && id == expert`) and the borrower's pack use the same predicate on the same all-gathered ids.
  - `num_slots = Σ routes` is never below the number of taken rows, so the guard at `expert_lending.cuh:221` never drops a row.
  - Padding slots add exact zeros (`:234`).
  - Borrowed weights are copied bitwise. Scales are gathered by physical id under the trivial placement, which `_check_expert_location` enforces.
  - The one difference: a lent route's contribution is rounded to bf16 on its own in the borrowed call, then added to the borrower's bf16 partial (`index_add_`, `muse_spark_expert_lending.py:349`). That is one extra bf16 rounding of a partial sum, the same class as the bf16 hop rounding of the NCCL reduce-scatter. The patch itself refuses lending under deterministic inference for this reason (`layernorm_sp_hook.py`).
- **Verify attention** (`verify_attention.cuh`):
  - fp8 Q×K and P×V with fp32 accumulation and FA3's offset of 8 for P. Stock also casts Q to fp8: `flashattention_backend.py:1436`.
  - Split-KV merges in fp32; `ex2/rcp/rsqrt.approx` in the softmax and norm-gate.
  - The QK-norm sum order copies the stock Triton tree.
  - The kernel uses `cvt.rn.satfinite` where torch's `.to(e4m3)` gives NaN on overflow. This cannot matter for q and k: they come from a weightless RMS norm over 64 dims, so |x| ≤ 8. For v it matters only above 448.
- **Other changed paths:**
  - SP replaces all-reduce with reduce-scatter + all-gather, and GEMMs run at shard rows.
  - `gemm_ag` on SM90 uses slice GEMMs (already in patch-M).
  - All are order-only differences.
- **Judge correctness on V9 checks:** decode KL 0.014 / 0.017 (bound 0.035); prefill KL 0.051 (bound 0.11); prefill top-1 0.80 / 0.84 (minimum 0.62); later-turns agreement 0.97.

### N3 — NOTE, area 1: lending is exact only if a row's top-k expert ids are distinct
`taken_slot` (`expert_lending.cuh:83-91`) moves only the last matching slot, while the donor mask drops every matching slot. A duplicated id would therefore lose a route. Top-k over finite logits never repeats an id, so this is a robustness note.

### N4 — NOTE, area 3: lean8s reads one key position just outside the sliding window
- **Where:** `verify_attention.cuh:1527-1543`. Keys `P-2048 … P-1` are read before `griddepcontrol.wait`.
- **What happens:** position `P-2048` is outside the window for every query; the mask zeroes it. The read is safe as long as SWA page-table entries are in-range pool indices.
- `attn8` reads only inside its range.
- Separately, `griddepcontrol.launch_dependents/wait` in this kernel are no-ops: the launch sets no PDL attribute (`LaunchKernel(...).enable_cluster`).

### N5 — NOTE, area 3: things that still happen for the first time during serving
- The JIT expert variants are all built at capture: rows8, rows32 and full through the verify graphs, route_rows through prefill graphs of 1,025–2,048 rows. The lending kernels load in `prepare`, the routing kernels in `prepare_before_cuda_graph_capture`, and the IPC peer mappings are touched at load.
- Still first-use at runtime:
  - Stock Triton specializations outside the warmed qk-norm set.
  - NCCL lazy protocol connection for message sizes the warm-up did not use (the warm-up used 2 KB and 32 MB).
  - Host-only `verify_attention_plan` / occupancy queries for new keys.
  - The fc gatherer rendezvous (R4).
- All of these are rank-symmetric.

### N6 — NOTE, area 2 (special-casing): constants and thresholds, all generic size or capacity rules with no branch on user count
- **SP and lending thresholds:**
  - SP from 4,096 rows: above the custom all-reduce's 16 MB.
  - Lending from 5,120 rows, measured on "recorded routing".
  - Lending caps: 512 minimum moved routes, 512-route borrower charge, at most 8 loans, 4 lent / 2 borrowed per rank, split units of 8.
- **Expert kernel:**
  - `_MAX_ROWS_PER_LAUNCH = 20480` (muse_spark_nvfp4_experts.py:37). Its comment derives it from "16,384 tokens … on the mean rank of 8": the default chunk size; correctness holds at any size.
  - Builds by size: rows8 for fewer than 9 tokens and rows32 for up to 32 (`_variant`, :109). These coincide with 1 and 4 users × 8 draft tokens, but they are justified as capacity classes (one 8-column mma pass; the MPASS table has 64 entries) and apply to any batch of that size.
  - `dqgrab = M==1 ? 1 : 2` (launch.cuh:249).
  - The kernel comment at :580 says "measured on H200 at 16 and 32 requests", but the policy is keyed on `nW >= G`, a work shape.
- **Attention and projections:**
  - `_SM90_MAX_TOKENS {4096: 512, 8192: 64}`.
  - Verify kernel `BLOCK_TOKENS = 8` (equal to `--speculative-num-draft-tokens`, with a fallback to the stock chain) and `_LEAN_WINDOW = 2048` (the model's sliding window).
- **Warm-up sizes:** 2048×8192 elements; qk-norm rows 8192 / 65536.
- The diff contains none of 74160, 753, 220, 13, user counts, or any prompt or token content.

### N7 — NOTE, upstream-review: default-on switches and effects outside this benchmark
- **Default-on switches** (all `True`):
  - `SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL`
  - `SGLANG_OPT_MUSE_SPARK_VERIFY_ATTENTION`
  - `SGLANG_OPT_DFLASH_SPLIT_FC`
- **Effects beyond this model and benchmark:**
  - The DFlash split fc changes every DFlash draft at TP>1.
  - `CUDA_MODULE_LOADING=EAGER` applies to any model run with `--enable-layernorm-sp`.
  - `_check_expert_location` (muse_spark.py:620-635) now makes Muse Spark reject `--init-expert-location` and redundant experts.
  - `full_cuda_graph_backend.py:219` keeps the dummy-batch inputs of every captured shape alive.
- **Stale docstring:** muse_spark_nvfp4_experts.py:4 says "launches of up to 8,192 local routes"; the real figure is 20,480.
- No debugging leftovers: no prints, TODO, pdb, or logging added.

### N8 — NOTE, area 4: state kept between calls
Every item has a fixed size and is reset by the call protocol or stays constant.
- **Expert scratch** (one per device, shared by all builds and layers; requires calls on a device to be serialized):
  - Sentinel rows: each call restores the rows the call before the previous one wrote in the other copy, so exactness rests on every inter/zbuf write being recorded in `prev_routes`. I checked both builds and the borrowed call; it holds.
  - Counter sets alternate by `gen` parity (see N1).
  - The token / inter tile scratch is fully rewritten before each read and gated by counters.
  - `SCRATCH_PAIRS` is the same for every build. This fixes a mismatch patch-M had, where the per-copy row count depended on the build.
- **Lending:**
  - Scratch: unused slots can hold stale weights but are never addressed.
  - Scales are written per pass on the main stream.
  - The pull stream waits for all prior main-stream work.
- **Verify-attention workspace:** the last arriver resets the counters and partial sums.
- **Plan caches:** bounded (≤ about 32 × 2 × a few context-width buckets).
- **Peer IPC mappings:** process lifetime.
- **Module-level Python state:** `_sp_config` (set once), `_collective_stream` (created, unused).
- An aborted request cannot leave a pass half done, because passes run to completion.

---

## Memory items (flags as audited)

| Item | Bytes | When allocated | Effect on peak against stock |
|---|---:|---|---|
| Expert-kernel scratch: inter 335,560,704 + zbuf 335,560,704 + token_tiles 192,544,768 + inter_tiles 192,544,768 + prev_routes 40,960 + ctrl 4,096 | **1,056,256,000** | at weight load (`_process_weights_for_experts_kernel`) | allocated before the KV pool is sized, so it shrinks the KV cache rather than adding to the peak |
| Lending scratch tables: w13 603,979,776 + w2 301,989,888 (full 32-expert shape, only slots 0–1 used) + scales 256 | **905,969,920** | in `prepare()` at load | same: shrinks the KV cache |
| Packed expert weights against native NVFP4 | 905,969,664 per layer, the same as native (originals freed) | load | 0 |
| `CUDA_MODULE_LOADING=EAGER` code | about 2.2 GB (author's measurement; not verifiable here) | context creation | before KV sizing |
| Verify-attention workspace: partials 4,595,712 + counters 528 + scale 4 | 4,596,244 | model construction | negligible |
| DFlash fc symmetric all-gather buffer, 16384 × 4096 bf16 (plus signal pad and any multicast granularity rounding) | 134,217,728+ | first eager draft call | adds to peak; lazy |
| `gemm_ag` push capacity on SM90 (512×4096×2 = 4,194,304; 64×8192×2 = 1,048,576) | ≤ 4,194,304 | model construction | negligible |
| Per call: route-row layout table (16,384 tokens) | 2,320,416 | transient | negligible |
| Per lending pass on a borrower: `index_select` rows + outputs (`num_slots` × 8,192 B each), ids/weights `num_slots` × 64 B, mask out rows × 32 B | ≤ about 2 × 134 MB at 16K slots; typically 4–35 MB | transient, variable size | small fragmentation |
| Eager SP pass activations (16,384 rows; e.g. gathered expert input / partial 134,217,728 each) | measured as 0.9–1.8 GB of dynamic use over stock | transient | the source of R2 |
| Flag `mem-fraction-static` 0.73 (stock 0.85) | KV cache 17.77 GB against stock's 37.64 | startup | −11.2 / −10.4 GB starting margin (startup_available 31.9 / 31.07 against 20.68) |
| Flag `cuda-graph-max-bs-prefill=2048` (stock captures up to 16,384) | prefill graphs 2.52–3.22 GB against stock's 15.79 | startup | big saving, but passes above 2,048 rows become eager |
| Flag `swa-full-tokens-ratio=0.15` | moves the KV split from SWA to full (3.25M full / 0.49M SWA tokens) | startup | no change to the total |
| Flag `hicache-size=80` (stock 160) | host memory only | startup | 0 GPU |
| `min-free-slots-delay=12` | scheduler only | — | 0 |

Judge-reported "weight" memory: V9 72.443 GB against stock 69.85 (+2.59). Both scratches account for 1.96 GB of that.

---

## Patch-format rule compliance (verified with a script)
- Size 388,136 B, under 400,000 (and under 409,600).
- 37 files, all under `python/sglang/`, none under `srt/model_loader/`.
- No renames, deletions, mode changes or binary hunks.
- Extensions: `.cuh` and `.py` only.
- Longest added line: 120 characters. No non-ASCII in added lines.
- Readable source, nothing encoded.

## Files in the diff, each read in full
1. `kernels/jit/csrc/kvcacheio/staged_write_back.cuh`: coalesced D2H copies of contiguous page runs; exact, bounds unchanged.
2. `kernels/jit/csrc/muse_spark/expert_lending.cuh`: histogram, mask and pack kernels; the exactness proof is in N2/N3.
3. `kernels/jit/csrc/muse_spark/nvfp4_experts.cuh`: the persistent kernel: schedule, producer/loader/helper/reducer/consumer, W/A paths, combine, sentinel and generation protocol (N1, N2, N8).
4. `kernels/jit/csrc/muse_spark/nvfp4_experts_launch.cuh`: host entries, shape checks, tensor maps, launch loop (constant grid).
5. `kernels/jit/csrc/muse_spark/nvfp4_experts_ptx.cuh`: PTX helpers, dequant, sentinel helpers, `to_bf16` / `rb`.
6. `kernels/jit/csrc/muse_spark/nvfp4_experts_routes.cuh`: the 5-kernel route-row layout; launch partition and per-token single launch checked.
7. `kernels/jit/csrc/muse_spark/verify_attention.cuh`: attn8 / attn8w / lean8s, merges, finalize, host plan checks (N2, N4).
8. `kernels/ops/attention/__init__.py`: kernel registration only.
9. `kernels/ops/attention/muse_spark_qk_norm_rope_store.py`: a rename to a public function, plus the warm-up.
10. `kernels/ops/attention/muse_spark_verify_attention.py`: plans, workspace, op.
11. `kernels/ops/communication/muse_spark_all_gather.py`: SM90 `projection_max_tokens`.
12. `kernels/ops/moe/__init__.py`: registration only.
13. `kernels/ops/moe/muse_spark_expert_lending.py`: Python wrappers; pair padding.
14. `kernels/ops/moe/muse_spark_nvfp4_experts.py`: scratch, variants, packing, scale re-encoding, op.
15. `kernels/ops/moe/muse_spark_routing_jit.py`: `load_kernels` warm-up.
16. `srt/arg_groups/field_order.py`: field order only.
17. `srt/arg_groups/fields/exec_.py`: recorder-min-tokens field and EPLB help text.
18. `srt/arg_groups/fields/parallel.py`: `layernorm_sp_min_tokens` and `layernorm_sp_lend_experts` fields.
19. `srt/arg_groups/layernorm_sp_hook.py`: validation of lend/marlin/backend combinations.
20. `srt/arg_groups/parallel_hook.py`: swap-EPLB versus DP-attention guard.
21. `srt/entrypoints/engine.py`: `CUDA_MODULE_LOADING=EAGER` under SP.
22. `srt/environ.py`: three new default-on switches.
23. `srt/eplb/eplb_algorithms/__init__.py`: swap dispatch (EPLB off).
24. `srt/eplb/eplb_algorithms/swap.py`: swap algorithm (off with these flags).
25. `srt/eplb/eplb_manager.py`: changed-layer filter (EPLB off).
26. `srt/eplb/expert_distribution.py`: recorder thresholds (no-op by default).
27. `srt/eplb/expert_location.py`: `logical_to_single_physical_map`.
28. `srt/layers/communication/muse_spark_gemm_ag.py`: push reservation per n.
29. `srt/layers/layernorm_sp.py`: `configure_sp`, `runs_sp` threshold, scatter/gather, dormant pipelined code, warm-up.
30. `srt/layers/muse_spark/muse_spark_expert_lending.py`: planning, prepare/IPC, pull, run (R1, N2).
31. `srt/layers/muse_spark/muse_spark_fp4_moe.py`: kernel gating and forward hook.
32. `srt/layers/muse_spark/muse_spark_nvfp4_moe.py`: packing at load, deleting the natives, `prepare`.
33. `srt/model_executor/runner/base_cuda_graph_runner.py`: gc disabled during capture.
34. `srt/model_executor/runner_backend/full_cuda_graph_backend.py`: capture-input retention.
35. `srt/models/dflash.py`: split fc + multimem gather (R4).
36. `srt/models/muse_spark.py`: verify-kernel gating, SP-gathered experts, lending integration, warm-ups, expert-location checks.
37. `srt/models/muse_spark_omni.py`: expert-location config passthrough.

## What I could NOT verify by reading
- The actual cause of patch-U's hang, and therefore whether V9 is immune (R1).
- Marlin's exact internal rounding points (how the global scale is applied, the dequant trick) and whether stock's SiLU, norm-gate and FA3 builds use fast-math intrinsics. I relied on the code comments and the judge's correctness numbers.
- That the persistent expert kernel and the verify kernels are free of deadlock and out-of-bounds access for every routing or context distribution, beyond the invariants checked above.
- How the judge measures memory (I assumed per-GPU peak against stock's peak), V9's 32-user peak, and the eager-loading and symmetric-memory footprints (multicast granularity).
- The number of expert-kernel calls per scored run (estimated from the judge's tok/s and acceptance, for N1).
- That evicted SWA page-table entries are in-range indices (N4).
- NCCL protocol and algorithm choices, and whether any stock Triton specializations are first compiled during the scored run.
