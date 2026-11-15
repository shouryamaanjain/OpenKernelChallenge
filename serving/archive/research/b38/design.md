# Design note: zero-copy pipelined SP collectives by block-cyclic sharding (Batch 38; no code)

**The idea.** Today rank r holds the contiguous rows [r*M/tp, (r+1)*M/tp) of the padded sequence. So a sub-collective
over row sub-block b gathers or scatters rows scattered across the whole sequence. That is what costs:
- the rank-major reorder copy of the qkv output (0.10 ms per layer, M);
- the gather copy of the o_proj input (part of the measured 0.107 ms o_proj overhead, M).

**Block-cyclic layout.** With P blocks of tp*n rows each, rank r holds rows [b*tp*n + r*n, b*tp*n + (r+1)*n) of every
block b, stored as [P*n, h]. Then:
- **Sub-all-gather b** (input rows [b*n, (b+1)*n) of every rank) returns tokens [b*tp*n, (b+1)*tp*n) in sequence
  order. The sub-GEMM can write straight into `output[b*tp*n:(b+1)*tp*n]` (`torch.mm(..., out=...)`, contiguous rows).
- **Sub-reduce-scatter b** takes the contiguous attention-output rows [b*tp*n, (b+1)*tp*n) and returns this rank's n
  rows of block b into `output[b*n:(b+1)*n]`.
- P = 1 is today's layout exactly.

**Value (E):** the removed copies are about 0.12-0.2 ms per layer, i.e. 7-12 ms per 16K chunk (-1.1..-1.9%), about
**+0.7..+1.2% score** on top of the pipelined version. Build it only if the judge shows the pipeline pays.

## The layout must be one per forward
P is today chosen per linear and per call from the collective's bytes (`_pipeline_parts`). A block-cyclic shard
layout is a property of the whole forward: every producer and consumer of shard rows must agree. So:
- `P_f = f(padded rows)` is fixed at the entry scatter (e.g. `min(4, rows * 16 KiB // 64 MiB)` at hidden 8192). It
  is stored beside `_sp_state.num_tokens` and read by every participant.
- **Padding becomes `ceil_align(M, tp * P_f)`:** up to 31 extra rows at tp 8 / P 4, against 7 today. They sit at the
  end of the sequence, i.e. in the last block, owned by the highest ranks' last rows.
- **Graphs:** `P_f` is a function of the bucket, so capture and replay agree.

## Every place where a shard's row order matters (V: located by reading wt-b)
| # | Where | What it does with shard rows | Change for block-cyclic | Bit-identical to patch-N? |
|---|---|---|---|---|
| 1 | Entry scatter, Muse: `models/muse_spark.py:1492-1497` -> `layernorm_sp.sp_entry_scatter` (`layernorm_sp.py:145-162`) | `tensor_split(tp)[rank]`: contiguous 1/tp | View [P_f, tp, n, h], take [:, rank], `.contiguous()` -> [P_f*n, h] (one copy of M x h bf16 per forward, about 0.1 ms at 16K) | yes: a row's values are unchanged, only its slot |
| 2 | Entry scatter, generic boundary: `layers/layer_boundary/stage.py:396-401` | same function, for models routed through layer boundaries | same function, so nothing extra; but see #9 | yes |
| 3 | Column g (qkv): `layernorm_sp.column_parallel_g_matmul` | gathers to sequence order (P = 1) or rank-major sub-blocks + reorder copy (pipelined) | sub-all-gather b -> natural rows; sub-GEMM `out=` the output slice; no reorder copy. The non-pipelined call (P_f = 1) unchanged | qkv output yes, up to cuBLAS's per-M algorithm choice (as today's pipeline); the all-gather has no arithmetic |
| 4 | Row g-bar (o_proj): `layernorm_sp.row_parallel_gbar_matmul` | reduce-scatter gives rank r rows [r*M/tp, ...) | sub-GEMM on contiguous input rows of block b (no gather copy); sub-reduce-scatter into `output[b*n:(b+1)*n]` | **no**, see "Reduction order" below |
| 5 | MoE pair: `_forward_sp_experts_gathered` (`muse_spark.py:1150-1181`): `sp_exit_gather` of expert input and of routes, experts, `sp_reduce_scatter` | gather is rank-major, scatter its inverse: order-agnostic as long as both use the same order | none required: rank-major concatenation of block-cyclic shards is a permutation of the sequence, and the reduce-scatter returns each rank its own shard rows | expert input rows: yes. Expert output per token: yes **if** the expert kernel's per-token result does not depend on token order (test U3). The reduce-scatter sum: **no** (owner changes) |
| 6 | Experts capturer: `muse_spark.py:1060-1066` (`sp_exit_gather(topk_ids)`, "in full unpadded token order") | promises sequence order to the capturer (routed-experts output, recorder) | an order-aware exit gather: P_f sub-gathers into natural ranges, or gather + one `index_select` by the inverse permutation (topk ids are small) | yes (ids are not reduced) |
| 7 | DFlash aux taps: `muse_spark.py:1596-1607` (`pack_aux_hidden_states` then `sp_exit_gather(aux, num_tokens)`); the draft writes its KV per position | needs sequence order for the draft context | order-aware exit gather (sub-gathers into natural ranges, zero copy: [16384, 5 x 8192] bf16 is 1.34 GB, too large to permute after the fact) | values: no, after the first o_proj (they inherit #4's order change); order: preserved |
| 8 | Logits exit: `logits_processor.py:564` -> `maybe_exit_gather` (`layernorm_sp.py:218-240`) for `hidden_states` and `hidden_states_before_norm` | last-token positions index the gathered rows | order-aware exit gather | as #7 |
| 9 | Omni prefill exit: `muse_spark.py:1611-1615` | same as #8 for `input_embeds` forwards | order-aware exit gather | as #7 |
| 10 | Layer-boundary layouts: `layers/layer_boundary/factories.py:107-120` (`Layout.sharded_over(..., TokenAxis.ATTN_TP)` for `SEQUENCE_PARALLEL`) and LoRA row publication (`stage.py:388-391`, `publish_attn_lora_rows`, `publish_ffn_lora_rows(..., steps.entry.input_rows)`) | declares contiguous ATTN_TP sharding; LoRA picks adapters per row from it | block-cyclic needs a new `Layout` kind, or a validator rejecting block-cyclic with LoRA (Muse SP is not used with LoRA today, E) | n/a |
| 11 | Padding rows: zero-padded at entry (#1) and in `row_parallel_gbar_matmul` (`F.pad` of x); narrowed off at every exit gather | today the padding is the last rank's last rows | still the sequence's last rows; with `tp * P_f` alignment they can span the last block of several ranks; exits narrow after restoring order | yes |
| 12 | `set_sp_num_tokens` / `sp_num_tokens` | the unpadded count | unchanged; add `P_f` next to it | - |

**Not order-sensitive (V):**
- Norm-residual boundary kernels, the router and the pre-expert norm: all row-wise, no positions.
- Attention: runs on the gathered sequence-order rows; RoPE and KV writes use `forward_batch.positions` / `out_cache_loc`
  in sequence order.
- The EPLB recorder: counts per expert.

**Reduction order (why outputs are not bit-identical to patch-N, E):**
- In a ring reduce-scatter, the chunk destined to rank c accumulates c+1, c+2, ... and ends at c, so a token's
  summation order across ranks depends on its owner.
- Block-cyclic sharding changes most tokens' owners, so the o_proj and MoE reduce-scatter sums are added in another
  rank order from layer 0 on. Same numerics class as SP against non-SP; low bits differ.
- The current pipelined version keeps every token's owner, which is why it stays bit-identical to the unsplit path
  under ring (M: P = 1..8 on the rig).

## Expert kernel and token order
- Under block-cyclic the gathered expert input is in "rank-major of block-cyclic shards" order, not sequence order.
- If each token's output is computed per row (fp32 K-accumulation per row, the 8 routes combined in a fixed order),
  the result per token is order-independent.
- Batch 21/25 dumps were bit-identical across builds, launch boundaries and route-row slots, which points that way
  (E). It still needs test U3.
- Order changes only which tokens share a launch (1,024 / 8,192-row launches) and the m-tile fill per expert. That
  is time only, within noise for a permutation this mild (E).

## Tests on the rig (multi-rank on one GPU, `NCCL_MULTI_RANK_GPU_ENABLE=1`; single GPU for U3)
- **U1. Round trips:** entry scatter then every order-aware exit gather (#6-#9) is the identity on the unpadded rows.
  Cases: M in {tp*P*n, M % (tp*P) != 0, M < tp*P}, P_f in {1, 2, 4}.
- **U2. One decoder layer, block-cyclic against contiguous:**
  - qkv output bit-identical (gather only);
  - o_proj output within a bf16 reduction-order tolerance;
  - the same for the MoE output.
- **U3. Expert kernel permutation invariance:** `muse_spark_nvfp4_experts` on tokens in sequence order and in the
  block-cyclic rank-major order, outputs un-permuted, all four builds, bit-identical.
- **U4. Tree pair against patch-N on the 4-rank model:** greedy tokens equal on most prompts; hidden and aux states
  within tolerance; acceptance length unchanged within noise.
- **U5. Breakable-graph capture** at a bucket >= 8,192 rows (default graphs), replay against eager, bit-identical
  within block-cyclic.
- **U6. Lengths:** M not divisible by tp * P_f, and M < tp * P_f.
