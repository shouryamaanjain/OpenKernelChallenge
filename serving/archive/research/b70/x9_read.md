# Batch 70 job 5: independent read of the Nov 18 tree (snap-X9 = wt-v, patch-X9.diff 914a160d0b9f4a2c, 396,927 B)

## Composition (V, file compares)

**X9 against X7 (V7 + replicas) changes exactly four files:**

| File | Compared with | Result |
|---|---|---|
| `srt/entrypoints/engine.py` | snap-V8 | byte-identical: V8's eager block |
| `srt/layers/layernorm_sp.py` | `research/b69/trim/layernorm_sp.trim2.py` | byte-identical: the trim |
| `srt/layers/muse_spark/muse_spark_expert_replicas.py` | `research/b69/table/tree/` (v2) | byte-identical |
| `srt/models/muse_spark.py` | — | only the 5-line call site, as in my v2 diff |

- The four files parse.
- The only callers of the replica module are `muse_spark_nvfp4_moe.py` `allocate(...)` (unchanged API) and the new
  call site.
- No rig tool calls the old `plan_replicas(routes_list, ...)` signature.

## (a) The v2 call site against the trimmed SP module: consistent (V)

- **`sp_num_tokens()`:** set by `sp_entry_scatter` (trim2 L151-152) to the forward's real token count before
  padding. In the forward it is set once per SP target forward, before any MoE layer. The draft model's forward comes
  after the target's, so nothing overwrites it in between.
- **Row order of `routes.topk_ids`:**
  - `_gather_sp_routes` gathers `cat([scores, ids])` with `sp_gather_shards` = `sp_exit_gather(shard,
    num_tokens = rows × tp)` (trim2 L219-223), one all-gather of the shards end to end.
  - With the contiguous layout, `sp_entry_scatter` takes shard r = rows [r·P/tp, (r+1)·P/tp) of the padded sequence
    (`tensor_split`, L162).
  - So the gathered rows are in **token order, with the padding rows last**. In U-style trees with the block-cyclic
    layout that was not so; trim2 makes it unconditional.
- **Padding rows excluded:** `routes.topk_ids[max(0, n - 8192) : n]` with n = `sp_num_tokens()` takes the last
  8,192 real tokens and never a padding row. A pass with fewer than 8,192 real rows (from 5,113, the lending floor)
  uses all of its real rows.
- **The ids** are int32 `[rows, 8]` (made contiguous in `_gather_sp_routes` when the pass lends), copied to the host
  once per layer. The fill runs only in the lending branch, at the layer's first lending pass, before
  `run_experts`.

## (b) The rig shim anchors for replicas: all present (V)

Each edit in `rig/shim/sitecustomize.py` L256-283 finds its anchor exactly once in X9's
`muse_spark_expert_replicas.py`:

| Switch | Anchor | Count |
|---|---|---|
| `RIG_LOG_REPLICAS=1` | `    replicas.filled = True\n` | 1 |
| `RIG_REPLICA_BREAK=rows` | `        if host == tp_group.rank_in_group:\n` | 1 |
| `RIG_REPLICA_BREAK=table` | `    replicas.table[: len(entries)] = torch.tensor(entries, dtype=torch.int32)\n` | 1 |
| `RIG_REPLICA_BREAK_SCALE=1` | `            replicas.w13_scale[row] = experts.experts_w13_scale_all[expert]\n` | 1 |

The names the log edit uses (`tp_group`, `plan`, `entries`; `host` in its generator) all exist in v2's `fill`.
`tests/chain/chain_replicas.sh` sets no SP-pipeline switch.

## (c) Chain lines that will fail for a reason that is not a defect (V)

**The cause.** The trim removed `_collective_stream`, so the shim edit behind **`RIG_LOG_SP_PIPELINE=1`** (anchor
`    return torch.cuda.Stream(device=device_index, priority=-1)\n`, sitecustomize L192-197) has no anchor in X9's
`layernorm_sp.py`. The shim raises "rig shim: expected exactly one of [...]" **at import**, so every launch with that
switch fails to start.

**Lines in `tests/chain/chain_V5.sh`:**

| Line | What it does | Effect on X9 |
|---|---|---|
| 45 | `SHIM="RIG_LOG_SP_PIPELINE=1 RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1"` | every launch passing `EXTRA_ENV_MORE="$SHIM..."` fails at import: L64 (Q steps), L87 (the lending negative control), L119 (X16 steps), L146 |
| 52 | `shim_anchors K0-shim ... RIG_LOG_SP_PIPELINE=1 ...` | **K0-shim FAIL** ("missing anchors: 1") |
| 208 | S9 rebalancer soak, `EXTRA_ENV_MORE="RIG_LOG_SP_PIPELINE=1"` | fails at import |

**Fix on your side:** drop `RIG_LOG_SP_PIPELINE=1` from `SHIM` and L52 / L208 for trimmed trees. Or make that shim edit
a list with an alternative anchor that exists in trimmed trees (the shim accepts exactly one match of a list).

**Others:**
- **Same failure, W-line only:** `RIG_LOG_OPROJ=1` (anchor `_PIPELINE_MAX_PARTS = 4\n`, removed) and
  `RIG_OPROJ_BREAK=1` (the all-to-all regroup line). Neither is used by the V5 / replicas chains on X9.
- **Still match on X9:** the `RIG_SP_ORDERED_EXPERTS=1` edits in `models/muse_spark.py` (the three `sp_gather_shards`
  / `sp_reduce_scatter_shards` lines, each found once). They are now no-ops in effect: shard order is token order.
- **`chain_lib.sh` `tree_markers V5`** greps for markers X9 still has: the one-launch `_MAX_ROWS_PER_LAUNCH`, the
  lending field, `swap.py`, and "does not support --init-expert-location". **It passes.**
- **The two known "FAIL" lines** comparing against pipelined-layout references remain, as on V7.

## Verdict

The three parts do not interfere. The v2 call site gets token-ordered, padding-free rows from the trimmed SP module,
and the replica shim anchors match. The only expected chain failures come from `RIG_LOG_SP_PIPELINE=1` (and the
W-line o_proj switches), whose anchors the trim removed by design.
