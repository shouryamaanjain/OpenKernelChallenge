# Decode-glue plan for patch-N (Batch 40, job 3)

**Sources and labels:**
- M = measured on the rig: `rig/decode_anatomy_b/{c1,c4}.sqlite`, captured from `wt-b` on Nov 14 17:02. That tree has
  the decode reorder, i.e. patch-N's decode device code. The rig is TP1, rank-shaped (`muse-L5-rank32`), 5 layers,
  `SGLANG_SIMULATE_ACC_LEN=4.05`.
  - `anatomy_b/` holds `analyze.py`'s output.
  - `fork_join.py` (+ `.log`) gives op means over 144 / 94 graph replays (middle layers 1-3) and the
    branch-by-branch critical path.
- V = read: in `snap-N1` (frozen patch-N) for the model code, and in torch's own source at the judge image's commit
  (`5c4886908584`, `ext_torch/layer_norm_kernel.cu`).
- E = estimate.
- Score values use the Batch 37 conversion: -0.4 ms per step = +1.04%.

## Answer first
Three fusions, ranked by microseconds saved per layer for the least new kernel code. All three are bit-identical
by construction, and none touches the router.

| # | What | Saving per layer | Per step (62 layers) | Score | New code | Local proof |
|---|---|---|---|---|---|---|
| F1 | Pre-expert RMSNorm as a JIT kernel that reproduces torch's reduction tree exactly | -4.0..-4.4 us at 1 request; at 4 requests the same while the pooler branch is critical (E: yes on a real rank; rig: tied, -1.7 us) | -0.25..-0.27 ms (+0.02 ms from the final, embed and last post-FFN norms) | **+0.4..+0.7%** | about 70 lines device + 40 Python | yes: `torch.equal` against `F.rms_norm` on the TP1 rig |
| F2 | Attention-side all-reduce fused with the attention boundary (AR v2 one-shot push + `norm_residual` row math, as `all_gather_norm_residual` already does for the gather) | -3..-4 us (E) | -0.19..-0.25 ms | +0.5..+0.65% | about 150-200 lines | numerics via a loopback build; timing judge-only |
| F3 | After F1: the pre-expert norm inside the pooler's multimem all-gather (`gemm_ag`) | -2.5 us more (E) | -0.15 ms | +0.4% | about 100 lines | numerics via loopback only (multicast cannot run on one GPU) |

- **Do F1 first.** It is the only one whose saving shows on the rig and whose bit-identity can be proven locally:
  - no agreement risk;
  - no own judge check needed: it can ride on the next check;
  - its read is decode tok/s at 1 user.
- **F2 and F3 are the larger real-rank items**, but only the judge can time them.
- **Riders, all bit-exact, each worth under +0.1%:**
  - aux-cast fold (-9 us per step);
  - draft-KV writes 5 -> 1 (-11 us per step);
  - the split-bf16 router add folded into `routing_kernel` (up to -1.9 us per layer at 4+ requests, only if the router
    branch becomes critical after F1).

## 1. Per-layer critical path of one verify step (M: rig means in us, middle layers)
**1 request (8 tokens).** Layer wall 331 us; positive launch gaps 4.3 us per layer.

| Order | Kernel | Mean us | On the critical path? | Real TP8 rank (E, Batch 18) |
|---|---|---|---|---|
| 0 | aux cast fp32 -> bf16 | 1.33 | yes | only on the 5 DFlash tap layers |
| 1 | QKV `nvjet` split-K | 16.09 | yes | same (weight streaming) |
| 2 | `splitKreduce` | 1.96 | yes | same |
| 3 | verify attention (`lean8s` sliding / `attn8` full 15.2) | 6.14 | yes | same |
| 4 | o_proj | 8.32 | yes | same, **then a custom AR v2 one-shot push** (about 7-9 us, not on the rig) |
| 5 | attention boundary `muse_spark_norm_residual` | 5.22 | yes | same |
| - | fork | | | |
| 6p | pooler GEMM | 28.23 | **yes** | 1/8 slice (8.4 MB), about 4-5 us |
| 7p | pooler `splitKreduce` | 1.97 | **yes** | then a **multimem all-gather** (about 5-8 us) |
| 8p | **pre-expert norm** `vectorized_layer_norm` (torch) | **6.24** | **yes: the branch ends at +37.6 us** | same 6.2 us: the gathered [8, 4096] row is the same |
| 6r | router TF32 GEMM | 8.40 | no | [256 x 8192] fp32, 8.4 MB |
| 7r | router reduce | 17.41 (starved by 6p) | no | about 2 us |
| 8r | `routing_kernel` | 13.64 (starved) | no: the branch ends at +29.7 us | about 2.7 us |
| - | join; `moe_kernel` starts 0.45 us after the pooler branch | | | |
| 9 | `moe_kernel` | 218.3 | yes | about 55 us |
| 10 | unpooler | 26.10 | yes | 1/8 slice; its gather moves into the FFN boundary |
| 11 | FFN boundary | 4.24 | yes | `all_gather_norm_residual` (multimem) |

**4 requests (32 tokens).** Layer wall 537 us.
- Main path: QKV 16.80 -> reduce 2.14 -> attention 11.58 -> o_proj 8.66 -> boundary 4.18.
- Pooler branch: 28.98 + 2.26 + **norm 6.79**, ending at +39.1 us.
- Router branch: split-bf16 hi GEMM 12.71 -> reduce 13.02 -> lo GEMM 5.69 -> reduce 1.98 -> add 1.52 -> routing
  2.66, ending at +37.4 us.
- Then experts 411.6 -> unpooler 26.59 -> boundary 4.82.
- **On the rig the pooler branch is still critical, but only by 1.7 us.**

**What the rig cannot show (E):**
- A real rank adds two collectives on the main path: the attention AR, and the pooler's all-gather on the pooler
  branch.
- Its pooler and unpooler GEMMs are 8x smaller, and its experts are about 4x faster.
- Branch estimate at 8 tokens:
  - pooler: about 5 + 2 + 5-8 + 6.6 = 18-22 us;
  - router: 8.4 MB TF32 GEMM about 6-9 + 2 + 2.7 = 11-14 us;
  - so the pooler branch is critical by about 5-10 us.
- At 32 tokens: pooler about 20-24 us against the split-bf16 router about 15-18 us.
- **So on a real rank the pre-expert norm is on the critical path at both loads (E). Only a real TP8 timeline can
  confirm it.**

**Per-layer glue on the critical path** (not weight streaming, not experts):
- 1 request on the rig: about 24 us = reduce 2.0 + boundary 5.2 + pooler reduce 2.0 + norm 6.2 + FFN boundary 4.2 +
  gaps 4.3 (+ aux 1.3 on taps).
- A real rank adds the AR (about 8 us) and the pooler gather (about 6 us).
- Excluded:
  - the QKV and pooler split-K reduces: a custom GEMM cannot reproduce nvjet's MMA order, so removing them is not
    bit-exact;
  - the router chain: TF32, excluded by the brief.

## 2. F1: a bit-exact fast RMSNorm for the pre-expert norm
**Site:** `layers/muse_spark/muse_spark_layers.py:117`, `MuseSpark1xRMSNorm.forward`:
`F.rms_norm(x, (hidden,), weight, eps).to(dtype)`.
- Reached for the pre-expert norm from `models/muse_spark.py:1039-1047` (`normed_early`, before the join, on the
  pooler's stream).
- The same op serves:
  - the final norm, `:1507` (bf16 [T, 8192], 10.69 us M);
  - the embed norm, `:1490-1491` (no weight, 7.94 us M);
  - the last layer's post-FFN norm, `:1303-1306` (6.11 us M; check its class, `ffn_norm_cls`, before routing it).
- Dispatch only when all of these hold; otherwise keep `F.rms_norm`:
  - CUDA;
  - `x` bf16, contiguous, 2-D;
  - weight bf16 or None;
  - hidden 4096 or 8192;
  - T <= 512 (arbitrary bound: decode and verify sizes).

**What torch computes** (V: torch commit 5c48869, `layer_norm_kernel.cu:140-344, 1080-1110, 1162-1174`; geometry
M: the trace shows block 32 x 4, 24 B dynamic shared memory, one block per row):
1. One block of 128 threads per row (`thrx = x + 32y`).
2. Thread t walks 4-element chunks `X[4(t + 128k) .. +3]`, for k = 0 .. N/512 - 1, accumulating
   `sigma2 = sigma2 + v*v` in element order (`cuWelfordOnlineSum<rms_norm>`, :167-168).
3. Warp shuffle-down tree with offsets 16 .. 1 (:228-231).
4. Cross-warp tree `(w0 + w2) + (w1 + w3)` (:237-254).
5. `ms = sigma2 / float(N)` (:257), then `rstd = rsqrtf(ms + eps)` (:296).
6. `y = bf16_rn(w * (rstd * x))`, or `bf16_rn(rstd * x)` without a weight (:320, :334).
7. Built without `--use_fast_math` (comment at :189).
8. The vectorized kernel is chosen when dtypes match, N % 4 == 0 and pointers are 8 B aligned (:1162-1174). The trace
   confirms that path for these sites.

**The new kernel:**
- The same 128-thread mapping, the same per-thread chunk order, the same shuffle and cross-warp trees, the same
  division, `rsqrtf` and two multiplies.
- The differences that make it fast:
  - all N/512 chunks are loaded into registers up front (8 or 16 eight-byte loads in flight), instead of torch's
    strided loop and its second pass over X;
  - PDL wait / trigger (`griddepcontrol`), as the in-tree Muse kernels already do.
- Compile without fast-math. The in-tree JIT default is no fast-math: `--use_fast_math` is opt-in through
  `get_activation_cuda_cflags`, `kernels/jit/utils/arch.py:201-204`, V. So `/`, `rsqrtf` and FMA contraction match
  torch's flags.
- One sum stays to confirm: whether torch's `sigma2 + v*v` compiled to FFMA. That is nvcc's default (`-fmad=true`).
  The test decides; if it fails, read `cuobjdump -sass` of `vectorized_layer_norm_kernel<BFloat16, float, true>` in
  `libtorch_cuda.so` and mirror it.

**Bit-exactness argument:**
- Every fp32 operation and every rounding point is the same, in the same order. Only the load schedule changes, and a
  load schedule cannot change a value.
- The output rounding is RN in both kernels: c10's `BFloat16(float)` uses the device intrinsic on sm_80+.
- **Proof on the rig, before anything ships:** `torch.equal` (compare the int16 views) against `F.rms_norm`:
  - N 4096 / 8192; T 1, 8, 32, 128, 256;
  - weight None and the real effective weights;
  - inputs at scales 1e-4 .. 1e4, zeros and real activations;
  - in and out of CUDA-graph capture.
- Then a server pair against snap-N1 with hidden-state dumps compared **bit for bit** (not at tolerance).

**Saving per layer:**
- Torch takes 6.24 us at 8 rows and 6.79 us at 32 (M), plus a 0.42 us gap.
- The in-tree boundary kernel already does two norms plus a residual on [8, 8192] in 4.2 us (M). So a single register-
  resident 4096-wide norm should take about 2-2.5 us with a PDL gap of about 0.03-0.2 us (E).
- **Saving: -4.0..-4.4 us per layer on the critical pooler branch:**
  - rig 1 request: the full amount (the branch is critical by 7.9 us);
  - rig 4 requests: 1.7 us, after which the router branch is critical;
  - real rank: the full amount at both loads (E, section 1).
- **Per step:** -0.25..-0.27 ms at 1 request. The three once-per-step norms add about -0.015 ms (10.7 -> about 3,
  7.9 -> about 2.5, 6.1 -> about 2.5).
- **Score:** **+0.4..+0.7%**. The low end assumes it counts only at 1 request.

## 3. F2: attention all-reduce + attention boundary, one kernel (real rank)
**Sites:**
- o_proj, `RowParallelLinear(reduce_results=True)` at `models/muse_spark.py:335-339`; the verify call is at `:552`.
- Its all-reduce is CustomAllReduceV2's one-shot push: `kernels/jit/csrc/distributed/custom_all_reduce.cuh:140-209`,
  chosen at `custom_all_reduce_v2.py:389`.
- Then the attention boundary `self._fused_attn_boundary(...)` at `:1281-1286` (`norm_residual.cuh`).

**The fused kernel computes, per row:**
1. Push the local partial row to every peer, exactly as `all_reduce_1shot_push_kernel` does.
2. Poll the 8 slots and sum them with `reduce_vec` in rank order 0..7 in fp32, rounding once to bf16
   (`sgl_kernel/vec.cuh:142-159`, V). That is the AR output, bit for bit.
3. Keep that row in shared memory and run the boundary's row math on it: post-norm of the attention branch, gated
   residual into the fp32 stream, pre-FFN norm, and the fp32 router input at T <= 8.
- **Template:** `jit/csrc/muse_spark/all_gather_norm_residual.cuh` already composes a gather with the same boundary
  through `norm_residual.cuh`. F2 is its all-reduce twin.

**Bit-exactness:**
- Rank-order fp32 sum and one bf16 rounding, as today.
- The boundary math must keep its own CTA size (256 threads at 8 rows, 512 above, M from the trace), because its
  reduction trees depend on it.
- Restrict F2 to the one-shot-push size range (8-32 rows; at 256 rows the AR is two-shot).

**Saving:** the boundary's separate launch, its re-read of the AR output and one gap. About -3..-4 us per layer (E),
i.e. -0.19..-0.25 ms per step, **+0.5..+0.65%**.

**Testing:**
- Numerics: a loopback build. One process supplies the 8 partials; compare bit for bit against AR v2 followed by the
  boundary.
- Functionally, on the rig's 4-rank runs, if they get custom AR v2. The one-shot push uses P2P stores, not multicast;
  check the "All Reduce config" log line.
- Timing: judge only.
- Batch 18 cites upstream #47174 (open, "all-reduce + norm for Muse") as a reference; not re-read here.

## 4. F3: the pre-expert norm inside the pooler all-gather (after F1)
- **Site:** `layers/communication/muse_spark_gemm_ag.py:61-72` -> `jit/csrc/muse_spark/all_gather.cuh`, the poll
  phase.
  - Nothing reads the un-normed pooled row after the norm (V: `muse_spark.py:1028-1047`), so the fused kernel writes
    only the normed row.
- **Change:**
  - make the poll phase row-per-CTA with 128 threads, so it keeps F1's torch mapping (today 8 rows spread over about
    32 CTAs);
  - stage the gathered row in shared memory;
  - call F1's device function.
- **Bit-exact:** the gather is a copy, and the norm is F1's.
- **Saving:** F1's remaining launch, about -2.5 us per layer, -0.15 ms per step, +0.4%. It counts only while the
  pooler branch stays critical.
- **Test:** multimem cannot run on one GPU, so only a loopback numerics test is possible locally. Hence third.

## 5. Riders (bit-exact, small)
**Aux cast** (`models/muse_spark.py:1505`): the tap layer's FFN boundary writes the fp32 stream it already holds as an
extra bf16 RN copy.
- Saves 5 x (1.3 + 0.45) us, about 9 us per step.
- Touches both boundary kernels (`norm_residual`, `all_gather_norm_residual`).

**Split-bf16 router add** (`models/muse_spark.py:265-266`, `acc += mm(x, lo)`): `routing_kernel` reads both fp32
partials and adds them on load.
- It is the same single IEEE add of the same two operands, so bit-exact, and the TF32 path (T <= 8) is untouched.
- Up to -1.9 us per layer at 4+ requests, only once the router branch is critical (rig, after F1).

**Draft-KV writes:** the 5 `set_kv_buffer_prefix_valid_tiled` launches (`mem_cache/memory_pool.py:264`, eager tail,
1.4-1.7 us each + 1.3 us gaps) become one launch with a layer grid dimension, -11 us per step. The verify-prep
capture (#47200 template) is -30..-40 us per step but is Python plumbing.

**Not recommended:**
- the QKV and pooler split-K reduces (not bit-exact against nvjet);
- the router TF32 GEMM, its reduce and routing (excluded);
- the last-layer boundary through the fused kernel: it changes the target output's rounding points, about -25 us per
  step, not bit-exact.

## 6. Order of work
1. F1 kernel and unit test on the rig (compile only while no rig server runs).
2. A decode anatomy re-capture: the pre-expert norm should go from 6.2 to about 2.2 us, and the pooler branch from
   37.6 to about 33.5 us at 1 request.
3. A server pair, bit-identical against snap-N1.
4. Ride F1 on the next check: read decode tok/s at 1 user; expect about +1.5-2% decode (-0.26 ms of a real step of
   about 13-15 ms, E).
5. Then F2 (loopback test + rig TP4 functional) as its own check, read at 1 and 4 users.
6. F3 only if F2's check shows decode glue moving as modelled.
