# Batch 53 job 1: what the dummy model can and cannot see; rank-order coverage of patch-R / S2 (and U)

Labels: V = verified here (code read or CPU run), M = measured earlier by the rig (log cited), E = estimate.

## 1. Dummy model: TP shards are identical on every rank (V)

**The code path.**
- `DummyModelLoader` (snap-U1 `model_loader/loader.py:1517`) calls `initialize_dummy_weights`
  (`model_loader/weight_utils.py:1740`).
- That function walks `model.state_dict()`. For every floating-point entry it builds a **fresh generator seeded 1234**
  on the parameter's device and fills it with uniform(-1e-3, 1e-3). FP8 entries go through an fp16 temporary.
- Names ending `weight_scale_inv` / `weight_scale_2` are set to 1.0.
- Integer / uint8 entries (the packed NVFP4 codes) are left as allocated.

**Consequences.**
- At TP > 1 each rank allocates only its shard and fills it from the same seed. So the shards of one tensor are
  bit-identical across ranks whenever they have the same shape.
- **That covers every TP-sharded tensor.** qkv (column-parallel heads), o_proj (row-parallel K slices),
  vocab-parallel embedding and lm_head, dense-MLP gate_up / down, and each rank's local experts.
- **Replicated tensors are identical across ranks anyway.** Router weight and score bias, pre / post expert
  projections, norms, residual gates.
- **Same shape means the same values, across layers too.** Layer i's qkv equals layer j's.
- **On the dummy model at TP > 1, every rank computes identical head outputs and identical partial products for the
  same rows.**
  - This holds after any all-gather of rows: each rank holds the same rows and the same weight shard.
  - Therefore, any mistake that pairs "rank r's weight-shard result" with rank r' is invisible.
- **The experts output about zero.**
  - The FP8 block scales come out of uniform(-1e-3, 1e-3) cast to e4m3: about 98% are 0, the rest are ±2^-9.
  - The codes are unset.
  - The whole routed-expert path adds about zero, so it is blind to row-order AND rank-order mistakes alike: a route
    applied to the wrong row adds zero.
- **The shim adds layer aliasing.** `RIG_SHARE_EXPERTS` (default 1 at TP > 1 in `launch.sh`) aliases the experts of
  layers 1..N-1 onto layer 0's.

## 2. The `-e128-real` model is not real weights, but its shards differ across ranks (V, CPU read of the safetensors)

**How it was made.**
- It is a `RIG_DUMP_STATE` dump of a **TP1** dummy launch: the dump holds the fused `qkv_proj`, which
  `real_ckpt_fix.py` splits into q / k / v / gate.
- The dump sets FP8 tensors to 96.0 and uint8 tensors to `randint`. The real loader then slices the full tensors
  per rank.
- It is **not** a `real/make_real_slice.py` model. Those are the `muse-L5-real64`-style slices of the real checkpoint.

| Property (checked on `layers.0` / `layers.1`) | Value |
|---|---|
| bf16 range | \|v\| <= 1e-3 (dummy values) |
| k_proj rank halves / o_proj K quarters equal? | **no**: rank shards differ, so rank order is visible |
| k_proj / router layer 0 == layer 1? | **yes**: dense weights identical across layers |
| expert codes: layer 0 == layer 1, expert 0 == expert 32? | no / no (randint per tensor) |
| expert block scales / global scales | **all 96.0 / all 1.0: every expert has the same scales** |
| input scales | uniform ±1e-3 (unused by W4A16) |

**Blind spots left even on `-e128-real`:**
- **Layer-index mix-ups in attention / router / projections.** The layers are identical. Neither R nor S2 touches
  them.
- **Per-expert scale mix-ups.** All experts' scales are equal.
  - For lending this means a wrong scale slot or a wrong `experts_w13_scale_all[expert]` passes every server pair.
  - It is covered only by `tests/lending_values_check.py`, which uses distinct, rolled tables AND scales per rank
    (M: worst 2.9e-3 S2, 3.1e-3 v2).
  - The same holds for EPLB's scale bookkeeping in the same-placement pairs (unit: `tests/test_eplb_swap.py`).
- **GQA kv-head mapping at TP4.** The model has 16 heads and 2 kv heads, so ranks 0 / 1 (and 2 / 3) share a kv head
  and a swap within a pair is invisible. Not touched by R / S2.

## 3. Rank-order map for R (check 1) and S2 (check 2)

**The key distinction (V, by reading `snap-S2/srt/layers/layernorm_sp.py`).**
- In R's SP collectives nothing combines one rank's weight-shard result with another rank's in an order-dependent
  way:
  - the qkv all-gather moves activations, and each rank then applies its own column shard;
  - the o_proj reduce-scatter is a commutative sum of each rank's own partial.
- So their only "rank order" is row placement, i.e. a row-order mistake.
- **The dummy model sees row-order mistakes in attention (attention values are real there).** It does not see them
  in the expert path (zeros).
- The only weight-rank-dependent pieces in R / S2 are the **expert path**:
  - expert ownership `local_expert_offset`;
  - the pairing of routes with input rows;
  - lending's donor / peer-table / physical-id indexing.

| Piece | Rank-order (weight) dimension? | Dummy sees | Real-like coverage (`-e128-real`, 4 ranks) | Still uncovered |
|---|---|---|---|---|
| Pipelined qkv all-gather, parts sub-collectives (`_gather_matmul_into`) | none: a misplaced rank block = a token permutation | **yes**, row order (attention), at 8K (parts 2) and 16K (parts 4); N1 reference bit-identical (lending_chain3 first 16K prompt, M) | N1 vs R1 at 8,192-row chunks (`lnR1`): owner-unchanged rows bit-identical through 5 layers, others rounding + 2.2-2.7% tie flips (M) | parts 4 and odd-size parts 2 (e.g. 9,000-12,000-row single chunks) on real-like; low risk (generic indexing, dummy saw it) |
| o_proj reduce-scatter, parts sub-collectives (`_matmul_reduce_scatter_into`) | none (sum); only the row scatter | yes (row mixing across parts or ranks changes values) | same N1 vs R1 pair | same as above |
| Block-cyclic entry scatter / exit gather (`sp_entry_scatter`, `sp_exit_gather`) | none: row layout | yes | same pair | same |
| Routes gather + expert-input gather (shard order, `sp_gather_shards`, parts = 1 always) + expert reduce-scatter (`sp_reduce_scatter_shards`) | **yes**: rows must meet their own routes; experts belong to `local_expert_offset` | **no** (experts add about 0: blind to row AND rank order) | N1 vs R1 8K (the owner-unchanged rows carry expert contributions, bit-identical); S1 / S2 / U1 flags-off = R1 (`q*`, `rU1`, M) | **16K rows in the server with real expert values** |
| F1 (JIT RMSNorm) | none (per row, replicated weight) | yes (norm values real) | N1 (torch norm) vs R1 (F1): owner-unchanged rows bit-identical across 5 layers = F1 bit-exact at SP shapes (M); unit 799 bit-identical | nothing that matters |
| Verify attention kernel (patch-K, also in N1) | per-rank local heads; no cross-rank combine | per-head values yes; a rank-to-kv-head slip no | pairs are differential (same kernel on both sides) | not changed by R / S2; covered by `test_verify_attention.py` (random q / k / v vs a reference) |
| Route-row expert path (patch-L, also in N1) | yes (`local_start`) | no | differential only (same kernel both sides) | not changed by R / S2; covered by unit tests on random real-like experts incl. 16,384-token calls (`experts_rows_cases.py`, `test_nvfp4_experts.py`) |
| Lending (S2): mask, IPC pull from `peers[donor][expert - donor*32]`, scales by physical id, borrowed call `local_start=0`, `index_add_` | **yes** | **no** | same-tree on / off at 8K: lent rows ≤ 4.4e-3, others bit-identical; `RIG_LEND_BREAK` control far off (M); `lending_values_check.py` with distinct tables + scales (M) | **16K with real values**; scale slots only by the unit test (all scales equal on `-e128-real`) |
| EPLB same-placement pair (`validate_tree.sh` step 3: `run_eplb.sh 4 T -e128-real`, CHUNK / PGM 8192 = SP in graphs) | yes (placement) | no | A vs B same tree (M) | not R / S2-specific |

**Bottom line (V for the structure, E for the risk).**
- For R, the parts = 4 layout has no rank-order (weight) dimension. Its row order was checked on the dummy model at
  16K against N1.
- What 16K has never seen with real-like values is the **expert path and lending at 16,384 rows**. The code is the same
  at every size (parts = 1 for both expert gathers), so the prior risk is low (E < 5%). The run is cheap and the
  only open gap for R / S2.
- `lending_chain10.sh` (V1) repeats the dummy-only 16K step (`-e128h64`). That step is blind to v2's new paths at
  16K too.

**patch-U (check 3).**
- In `_all_to_all_matmul_into` the rank-order part (the K concatenation `incoming.view(tp, rows, width).transpose`)
  does not depend on `parts` (V).
- `parts` only groups rows: the dummy model saw that at 16K (15,554 / 16,384 rows ≤ 1.4e-3, the rest identical, M).
- The CPU indexing test covered 1 / 2 / 4 sub-blocks.
- So U at 16K is low-risk. The run below closes it on real-like weights for one launch more.

## 4. Cheapest rig command (existing scripts only; about 4 launches, 15-20 min of rig time at ~3.5 min / launch, E from `oproj-real-U1.out`)

**Setup.**
- Prompts 12000 (one 12,000-row pass, parts 2, odd size), 17000 and 20000 (one 16,384-row pass each, parts 4).
- `REUSE_A` launches only tree B; the comparisons are run explicitly on the dump directories.
- The KV pool is sized by `MAX_TOTAL_TOKENS` as noted (the 4 lending scratches leave little room at 16K).
- New tags only: no existing log or dump directory is overwritten.

```bash
cd /home/ubuntu/okc-work/serving/rig
S=/work/serving; D=/work/serving/rig/hid; L=12000,17000,20000
export RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto MAX_TOTAL_TOKENS=60000 CHUNK=16384 PGM=2048 TOL=1e9
LEND="RIG_LOG_SP_PIPELINE=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1"
# 1. R at parts 4 on real-like weights: N1 (contiguous, no pipelining) vs R1         [2 launches]
TAG=-r16 EXTRA_ENV_MORE="RIG_LOG_SP_PIPELINE=1" tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $S/snap-R1 $L 24
docker exec okc-serve python3 /work/serving/rig/tests/first_layer_stats.py $D/sppair-tp4-e128-real-r16-a \
  $D/sppair-tp4-e128-real-r16-b --min-rows 8192 --max-off 0.10
# 2. S2 + forced lending at 16K vs R1's dumps (S2 with the flag off = R1 bit for bit, M)   [1 launch]
TAG=-l16 REUSE_A=-r16 EXTRA_ENV_MORE="$LEND" FLAGS_MORE_B="--layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $S/snap-S2 $L 24
grep -h "rig: expert lending" logs/sppair-tp4-e128-real-l16/server-b.log | tail -2
docker exec okc-serve python3 /work/serving/rig/tests/lending_slice_check.py $D/sppair-tp4-e128-real-r16-b \
  $D/sppair-tp4-e128-real-l16-b --min-rows 8192
# 3. (check 3) U1 with both flags at 16K vs R1's dumps                                [1 launch]
TAG=-u16 REUSE_A=-r16 EXTRA_ENV_MORE="$LEND RIG_LOG_OPROJ=1" \
  FLAGS_MORE_B="--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj" \
  tests/run_sp_tree_pair.sh 4 -e128-real $S/snap-N1 $S/snap-U1 $L 24
docker exec okc-serve python3 /work/serving/rig/tests/first_layer_stats.py $D/sppair-tp4-e128-real-r16-b \
  $D/sppair-tp4-e128-real-u16-b --min-rows 8192 --max-off 0.10
```

**Pass criteria (E from the 8K results).**
- Step 1: far-off ≤ 10% (tie flips: 2-4%).
- Step 1, informational: "identical" ≥ about 4,096 rows of each 16,384-row pass, the rows whose owner is the same in
  both layouts (sub-block p of rank p). Fewer is acceptable if the rest is rounding-level: at 16K the expert kernel
  groups rows into more launches, and it is not bit-exact across groupings.
- Step 2: PASS of `lending_slice_check`, plus a lending log line showing loans.
- Step 3: far-off ≤ 10%.

**Optional negative controls at 16K** (one launch each). The 8K controls already showed the tests can fail.
- Step 2 with `RIG_LEND_BREAK=1` and `--expect wrong`.
- Step 3 with `RIG_OPROJ_BREAK=1` and `--min-off 0.90`.

**For V1 / lending v2:** run step 2 with `$S/snap-V1` (tag `-v16`). It replaces chain10's dummy-only 16K step.
