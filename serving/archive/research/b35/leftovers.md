# patch-M leftovers: what exists only for them, and what dropping each costs (Batch 35)

- Measured on `serving/patch-M.diff`: 322,392 bytes, 7,316 lines, sha256 96756318fc0bda5f. wt-b equals snap-M1.
- Line numbers are given in two forms: wt-b means the patched file; `pM:` means a line of patch-M.diff.
- The sizes are exact, from `measure_leftovers.py` (log: `measure_leftovers.log`):
  - It applies each removal to copies of the files, formats them with ruff 0.15.1 and byte-compiles them.
  - It regenerates the files' sections of the patch against 297e54fd with `git diff`.
  - It first checks that the regenerated sections equal patch-M's, byte for byte.
- The edited copies in `scratch/` are measuring artefacts, not a proposed diff.
- The numbers are against wt-b. After `in_scope.diff` they shift by a few bytes, because diff 05 rewrites
  `configure_sp`, which removal B also edits. A later removal diff must be rebased on in_scope.

## A. Muse static expert placement (`--init-expert-location`)

**What it is.** At load, each rank reads the logical experts a startup placement puts on it, and the router writes
physical ids.
- It works only through `--init-expert-location`. No candidate flag set uses it, and none of the rig automation passes
  it (checked by grep).
- It was dropped as a lever on Nov 14.

**Exists only for it** (all in `python/sglang/srt/models/muse_spark.py`):

| wt-b lines | pM lines | What |
|---|---|---|
| 16 | 6717 | `import re` (base imports `re` only inside two functions; this one serves `_LAYER_INDEX`) |
| 606 | 6922 | `_LAYER_INDEX` |
| 609-633 | 6925-6949 | `_static_expert_placement`: returns the placement. Its "one copy of every expert" check (619-623) must stay, see below |
| 641 | 6957 | `_static_expert_placement(config) is None and` in `_logical_to_physical_experts` |
| 646-647 | 6962-6963 | "--init-expert-location nor" in the elastic-EP error |
| 636-638, 692-694 | 6952-6954, 6978-6980 | the `config` parameter of `_logical_to_physical_experts` and its call site (needed only to reach the placement) |
| 1556-1561 | 7215-7220 | `self.expert_placement` and the NVFP4-only error |
| 1672-1685 | 7285-7298 | `_copy_expert_stack`'s placement branch: per-layer `index_select` of the logical rows |

**Shrinks the patch by 1,799 bytes and 39 lines (0.56%).**
- muse_spark.py's section goes from 27,175 B / 589 lines (+349 -33) to 25,376 B / 550 lines (+315 -33).
- The file goes from 1,959 to 1,925 lines.
- The figure is net of the replacement check below.

**What else has to change:**
1. **Reject a non-trivial placement.** This one is mandatory.
   - patch-M gives Muse `get_model_config_for_expert_location`, which online EPLB needs. So
     `compute_initial_expert_location_metadata` builds the metadata from `--init-expert-location` for Muse.
   - Without the loading branch, a non-trivial placement would load weights in logical order while the routing table
     sends tokens to physical ids: wrong outputs, silently.
   - So `_static_expert_placement` becomes a check, `_check_expert_location(config)`. It keeps the redundant-experts
     error and raises `"Muse Spark does not support --init-expert-location."` unless the placement is the identity.
   - It is called once in `MuseSparkTextForCausalLM.__init__`, in place of the 6 lines at 1556-1561.
   - It is a new user-visible error; today the flag works.
2. `_logical_to_physical_experts(*, layer_idx)`:
   - drops `config` (one call site, `MuseSpark1xMoE.__init__`);
   - its condition becomes `if not get_exec().moe.enable_eplb`;
   - the elastic-EP message no longer names `--init-expert-location`.
3. **No flag, field, hook or validator changes.** `--init-expert-location` is a base flag, and the arg hooks never
   mention it for Muse.
4. **Stays (generic, shared with every model's `init_by_eplb`):**
   - `expert_location.py`'s `physical_to_logical_map=None if current is None else ...` (pM 6143, 6151-6154);
   - `swap.py`'s `physical_to_logical_map is None` start (swap.py 158).
   - For Muse these become unreachable. For another model on swap they stay reachable.
5. **Tests a PR would want:** that a permuted `--init-expert-location` raises, and that redundant experts raise.

## B. Layernorm SP inside prefill CUDA graphs (Marlin experts)

**What it is.** The Marlin SP path runs its all-gather and reduce-scatter eagerly between the segments of a breakable
prefill graph (`eager_on_graph`). During capture a stub zeroes their outputs. This lets prefill forwards of
`--layernorm-sp-min-tokens` rows or more be captured.

**When it actually runs.** Whenever a captured prefill bucket reaches the SP threshold.
- **That includes the default flags.** Corrected in Batch 36: this said "the default largest bucket is 2,048", which
  is wrong.
  - With no `--cuda-graph-max-bs-prefill`, `memory_hook.py:233` sets the prefill graph's max_bs to
    `chunked_prefill_size`, which is 16,384 on H200 (the judge's stock column shows `prefill.max_bs` 16384).
  - The 2,048 in `cuda_graph_hook.py:327` is only the DeepEP adjustment's placeholder.
- So with the defaults, Marlin SP forwards of 4,096-16,384 rows are captured. This is check 1's configuration (patch-J,
  no `--cuda-graph-max-bs-prefill`): it works, is no faster than eager SP, and costs 10.46 against 2.91 GB of
  prefill-graph memory.
- Only the candidate's `--cuda-graph-max-bs-prefill 2048`, below the default threshold of 4,096
  (`_SP_GATHERED_EXPERTS_MIN_TOKENS`), keeps SP forwards out of graphs.
- It is also what a threshold at or below the largest captured bucket needs.

**Exists only for it:**

| File | wt-b lines | pM lines | What |
|---|---|---|---|
| `srt/layers/layernorm_sp.py` | 42-44 | 6219-6221 | `eager_on_graph` import |
| same | 85-87 | 6236-6238 | `_SPModelConfig.eager_collectives` and its comment |
| same | 94 (part), 98 | 6245 (part), 6249 | `configure_sp`'s `eager_collectives` parameter and assignment |
| same | 161-180 | 6275-6294 | `_all_gather_into`, `_reduce_scatter_into` (exist to be wrapped), `_zero_output` (the capture stub), the wrapper comment, `_eager_all_gather_into`, `_eager_reduce_scatter_into` |
| same | 186, 193-196 | 6300-6301 (-), 6302 (+), 6309 (-), 6310-6313 | `sp_exit_gather`'s eager branch; without it the function reverts to base and its hunk disappears |
| same | 207-210 | 6324-6327 | `sp_reduce_scatter`'s eager branch (the function itself stays: Marlin SP needs it) |
| `srt/models/muse_spark.py` | 1435 | 7191 | `eager_collectives=True` |
| `srt/arg_groups/layernorm_sp_hook.py` (B2 only) | 102-110 | 5707-5715 | rejection of the FULL prefill backend with Marlin SP |

**Shrinks the patch by:**
- **B1, eager machinery only (keep the FULL rejection): 2,397 bytes, 62 lines (0.74%).**
  - layernorm_sp.py's section goes from 5,893 B / 147 lines (+77 -11) to 3,537 B / 86 lines (+38 -8);
  - muse_spark.py loses 1 line.
- **B2, B1 plus the FULL rejection: 2,896 bytes, 71 lines (0.90%).**
  - The hook's section goes from 2,534 B / 54 lines to 2,035 B / 45 lines.
  - The Marlin branch keeps only its `return`, which still skips the FlashInfer-A2A dispatch check that follows.
- Neither figure includes the replacement check below: about +12 lines and ~0.7 KB, so B2 nets about -60 lines and
  -2.2 KB.

**What else has to change:**
1. **A startup check that no captured prefill forward runs SP.** This one is mandatory. Without the wrappers, a
   captured SP forward would put the collectives into the graph (PyNccl). That path was never run.
   - In `handle_layernorm_sp`'s Marlin branch, which runs after `handle_cuda_graph_config` and
     `handle_gpu_memory_settings` (`pipeline.py` 191 / 218 / 315), so the prefill buckets are resolved:
     - the largest captured bucket is `max(prefill.bs)` if `bs` is set, else `prefill.max_bs or 2048`, as
       `apply_deepep_adjustments` reads it;
     - if the prefill backend is not `disabled` and that bucket is at least the effective
       `--layernorm-sp-min-tokens`, raise a `ValueError` asking for `--cuda-graph-max-bs-prefill` below the
       threshold, or `--cuda-graph-backend-prefill disabled`;
     - the memory hook only lowers `max_bs`, so the check stays valid.
   - The effective threshold needs the default the model applies today. `_SP_GATHERED_EXPERTS_MIN_TOKENS` (4096) has
     to move from `muse_spark.py` to a place both can import (`layernorm_sp.py`), with the `None` resolution done
     once.
     - That touches the lines diff 03 rewords (the constant's comment).
   - `0` is a valid threshold, so test it with `is None`, not `or`.
2. **The FULL rejection** (B2) is redundant under check 1, because every captured forward is below the threshold
   both padded and unpadded. But FULL prefill with Marlin SP has never been run, so keeping it (B1) is the
   conservative choice.
3. **What the user loses.** With the check, `--enable-layernorm-sp` with Marlin experts **fails at startup under
   the default prefill graphs**, which capture up to 16,384 rows, above the 4,096 threshold.
   - Every user would have to add `--cuda-graph-max-bs-prefill` below the threshold or disable prefill graphs.
   - Any lower threshold makes the bound tighter still.
   - That is a usability regression for the real PR. It also means the graph path is what lets the default flags
     work at all, not only a lower threshold.
   - It argues for keeping B, unless the hook instead lowers the prefill max_bs automatically. That is a silent change
     of a graph setting, and maintainers dislike those.
4. **Flags:** none removed. `--layernorm-sp-min-tokens` stays, and its help text should mention the graph bound.
5. **Docs:** none in patch-M. The real PR's docs row for `--layernorm-sp-min-tokens` (Batch 34 diff 07) would gain
   that bound.
6. **Tests a PR would want:** that the check rejects bucket >= threshold and accepts bucket < threshold.

## Interactions
- A and B are independent of each other: different lines, and only `muse_spark.py` is shared.
- Both touch lines near `in_scope.diff`:
  - B edits `configure_sp` (diff 05);
  - B's constant move meets diff 03's comment;
  - A's call-site change is near nothing in in_scope.
- Write either removal on top of in_scope.
