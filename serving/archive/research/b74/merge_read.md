# Batch 74 job 2: the X12 / X13 merge read (snap-X13, frozen; o_proj + rebalancer-removal delta and its meeting points)

V = verified in snap-X13 / base 297e54fd / judge logs; E = estimate.

## (a) Load order and what runs first while serving with the o_proj flag

**Order (V):**
1. `load_weights` → `post_load_weights` (`muse_spark.py` L1958):
   - `warm_up_collectives()`: all-gather / reduce-scatter / all-reduce at 2 KB and 33.5 MB;
   - then, with the flag and TP > 1, `_replicate_o_proj()`: 62 all-gathers of the 16 MiB shard into the full
     [8192, 8192] weight, 7.75 GiB per rank, followed by a one-element-per-peer `all_to_all_single` probe.
2. Graph capture, with `prepare_before_cuda_graph_capture` (the V9 warm-ups) at its start.
3. KV sizing **after** capture: Muse sets `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=True` (`arg_groups/muse_spark_hook.py`
   L23; the judge log prints `max_total_num_tokens` after the capture lines).

Everything persistent is allocated before the pool is sized: the full o_proj weights, the replica banks, NCCL
connection buffers, and the modules loaded by eager loading and the warm-ups.

**First uses that remain while serving, with o_proj on:**
- **The first large `all_to_all_single`: nothing size-dependent is left.**
  - **Path:** torch 2.14.1 with NCCL 2.30.7. Without split sizes, torch calls `ncclAlltoAll`, which NCCL turns into
    point-to-point tasks (Batch 50, V).
  - **Connections:** the first point-to-point operation to a peer pre-connects all of that peer's p2p channels, whatever
    the message size (`enqueue.cc` 2651-2680, Batch 45 / 50, V). The buffers are fixed per connection: LL, LL128 and
    SIMPLE are all allocated at connect.
  - **Channels:** a large message uses more channels than the probe, but they are already connected.
  - **The probe:** it sends 2 bytes to every peer and receives from every peer, so both directions to all 7 peers are
    connected before sizing.
  - **Kernels:** NCCL's device kernels are one module, loaded at communicator init.
- **The GEMM** `torch.mm(features [rows, 8192], full_weight.t())`: cuBLAS heuristics on the first new M, host only.
  Its kernels are in already-loaded cuBLASLt modules: eager loading is on, since `enable_layernorm_sp` sets
  `CUDA_MODULE_LOADING=EAGER`. The workspace already exists on the main stream (every dense projection uses it).
- **The layout copy** in `features.reshape`: a stock elementwise copy kernel.
- **Capture runs only the stub:** `_eager_all_to_all_matmul_into` is `eager_on_graph(capture_stub=_zero_output)`, so
  capture never reaches PyNccl's `all_to_all_single`. SP and therefore o_proj run only in eager passes ≥ 4,096 rows
  (`muse_spark.py` L587: `o_proj_full_weight is not None and sp_active`).

**Removed arguments and fields (the 2a addition), V:**
- The op `muse_spark_verify_attention` passes 18 arguments to `forward`, matching the new FFI signature:
  `unit_scale` and the scale tensors are gone.
- No other X13 file calls the attention FFI. The rig tools (`tests/test_verify_attention.py`,
  `bench/verify_attn_plans.py`) call the op by keyword. `bench/verify_attn_plans.py` builds plans with kernel 2 / 0
  only, never attn8w on a sliding layer.
- `_sliding_plan` returns lean8s or attn8 only, so the new `CHECK_HOST(kernel != 1 || window == 0)` cannot fire from
  the op.
- Nothing outside the .cuh files reads `rr`, `dqgrab`, `n16`, `early_e`, `fastc` or any removed Sched field.
  `rig/bench/csrc/nvfp4_experts.rep_probe.cuh` is a separate old copy, used only by its bench.

## (b) Flag combinations (V, `arg_groups/layernorm_sp_hook.py` + `validate_layernorm_sp`)

S = `--enable-layernorm-sp`, L = lend, R = replicas, O = replicate-o-proj.

| Combination | Result |
|---|---|
| R without L, R ∉ 1..4 (also negative) | refused ("takes 1 to 4 and requires --layernorm-sp-lend-experts") |
| L, O (or R through L) without S | refused, each by name |
| S with DP attention (so any of L / R / O with it) | refused by `validate_layernorm_sp` (O's own DP check is redundant) |
| L or O with `--enable-deterministic-inference` / `--cpu-offload-gb` | refused |
| L with `--enable-eplb` or `--enable-memory-saver` | refused |
| O with `--enable-eplb` | allowed and working: o_proj does not touch expert placement. EPLB is as stock (next row). |
| `--enable-eplb` (with or without S / O) | **exactly stock 297e54fd** |
| O with megamoe | refused (O needs the Marlin runner, megamoe refuses Marlin) |
| L + R + O at TP8 / EP8 | working (memory only, see (d)) |
| S + L / R at TP4 / EP4 (Muse, 256 experts) | **accepted but inert** (next paragraph) |
| O + `--enable-memory-saver` | not refused (unverified edge, not our flags) |
| S + `--enable-deterministic-inference` alone | stock SP behaviour, unchanged |

**`--enable-eplb` is exactly stock.**
- These files are byte-identical to stock: `eplb/eplb_algorithms/__init__.py`, `eplb_manager.py`,
  `expert_distribution.py`, `expert_location.py`, `models/muse_spark_omni.py`, `arg_groups/parallel_hook.py`,
  `arg_groups/fields/exec_.py`. `swap.py` is gone.
- `models/muse_spark.py` and `layers/muse_spark/*` contain no EPLB symbol, as in stock.
- So EPLB on Muse takes stock's `from_model_config → None` path (`expert_location.py` L754-763; the recorder warns
  "Try setting `get_model_config_for_expert_location`").

**TP4 / EP4 inertness.**
- The expert kernel needs 32 local experts (`muse_spark_fp4_moe.py` L167). At EP4 that is 64, so `use_experts_kernel`
  is False, `sp_lends_experts` stays False, and the replica banks are never allocated.
- The flags are silently ignored there: no crash, but not a clear refusal either. The gate in job 3 fixes it.

**O + memory saver.** The full weight is derived in `post_load_weights`, which a weight update re-runs, so it follows
weight updates. Whether a memory-saver release / resume keeps it is unverified. L refuses the memory saver for the
analogous reason.

## (c) Leftovers of the removed wiring (V)

The patch's added lines mention EPLB only in the lending refusal and its help text (patch-X12 L6580 / 6644 / 6654).
There is no `swap`, recorder, `expert_location`, logical / physical map, rebalancer or placement name. No pipelining
name is left either (`_sp_parts`, `_padding_multiple`, pipelined rows): `nparts` / `key_range` in
`verify_attention.cuh` are the attention key split, unrelated.

## (d) Memory for Nov 19 (o_proj on): `research/b74/mem/oproj_pairs.py` / `.out`

**Anchor:** the judge's U check, which is the closest configuration (lending + o_proj at 0.78): pool 2,942,360
tokens, over stock -3.9 GB (V).

**Terms:**

| Term | Value | Status |
|---|---|---|
| KV per token per rank | 4,096 + 0.15 × 11,776 + 2,563 = 8,425 B | V |
| 0.01 of mem-fraction | 1.404 GiB | V |
| Replica row | 28.3 MB × 60 = 1.581 GiB | V arithmetic |
| Eager loading | e_b = 0.7 ± 0.3 GiB before sizing, e_a = 1.5 ± 0.5 after | E, from the rig |
| V9 warm-up NCCL buffers before sizing | w = 0..0.5; they also leave U's post-sizing peak | E |

- **U-anchored is conservative for the pool:** U also carried the pipelined collectives and the JIT RMSNorm (part of
  its about 3.6 GiB of non-weight static delta against M). X13 has neither, so the true pool is up to about 0.1M
  tokens larger.
- **Cross-check:** M → U = 12.21 GiB of static = o_proj 7.75 (V) + lending 0.84 (S2 − M, V) + 3.62 (point-to-point
  buffers 1.3-2.6 + U extras).

**Results** (central [low..high]):

| R | f | Pool | Over stock |
|---|---|---|---|
| 0 | 0.80 | 3.18M [3.11..3.25] | +0.16 [-0.59..+0.91] |
| 1 | **0.805** | **3.07M [3.00..3.14]** | **+0.86 [+0.11..+1.61]** |
| 2 | 0.805 | 2.87M [2.80..2.94] | +0.86 [+0.11..+1.61] |
| 2 | 0.81 | 2.96M [2.88..3.03] | +1.56 [+0.81..+2.31]: over the cap at the high end |
| 3 | 0.805 | 2.66M [2.59..2.73] | +0.86 |
| 4 | 0.805 | 2.46M | +0.86 |

**Verdict.**
- **Your first guess holds:** R = 2 at 0.805 gives 2.86M and about +1.0 GB, and R = 3 gives 2.66M.
- **Only R ≤ 1 keeps pool ≥ 3.0M with peak ≤ +1.9 over the whole uncertainty band.** R = 1 at 0.805, or R = 0 at
  0.80-0.805.
- **R = 2 needs f ≈ 0.815 for 3.0M,** about +2.3 GB over stock: no.
- **With T, the b73 floor is 2.8M:** R = 2 at 0.805 sits exactly on it at the low end.
- **R = 3 is below the 2.75M working set,** so it needs the host tier.

**Which numbers pin which term:**
- **Nov 17 V9 checks** (0.73, eager + warm-ups + lending, no o_proj, no replicas), against S2 (3,497,102 tokens,
  -10.4 GB):
  - the pool difference = e_b + w;
  - the over-stock difference = e_a - w.
- **Nov 18 X12 / X13 checks** (R = 4 at 0.78, T, o_proj off), against V9:
  - pool ≈ V9's + (7.02 - 6.32 GiB) / 8,425 B ≈ +89K tokens, if a row is 1.581 GiB;
  - over stock ≈ V9's + 7.0 GB.
  - A different pool pins the row cost.
- **The first Nov 19 check pins the o_proj delta,** against U's 7.75 + p2p, directly.
