# Batch 57 job 2: SP communicator warm-up for trees without the replicated o_proj (diff `warmup.diff`, against snap-V3)

**The diff** (V: applies to snap-V3 with `git apply --check`; ruff-clean; byte-compiles).
- **`layernorm_sp.warm_up_collectives()`:** returns unless SP's eager collectives are configured (`_sp_config.eager_collectives`,
  i.e. Muse with the Marlin runner) on more than one rank. Otherwise, on the TP group:
  - one `all_gather_into_tensor` of 1,024 bf16 per rank;
  - one `reduce_scatter_tensor` back;
  - it creates the high-priority `_collective_stream`.
- **`MuseSparkTextForCausalLM.post_load_weights`** calls it first. That reaches the omni class through `super()`.
- **Byte cost:** patch-V3 grows by **732 B**: layernorm_sp.py section +635, muse_spark.py +97 (merged into an existing
  hunk). 393,431 -> 394,163 B.

## Where, and whether the TP device group is usable there (V)
**The group exists before any loader runs.** `init_torch_distributed` (distributed environment + model-parallel
groups) runs in ModelRunner before `load_model`.

**`post_load_weights` runs on every rank, in every loader path:**
- **Default loader:** `MuseSparkTextForCausalLM.load_weights` ends with `self.post_load_weights()` (muse_spark.py:2009).
- **Dummy, sharded-state, remote-instance and remote-KV loaders:** they call the module-level
  `post_load_weights(model)` themselves (loader.py:1519, 1680, 3291, 3354, 3444; its docstring says so).
- **Overlapped load + capture:** `prepare_model_for_capture` calls it on the sentinel weights (loader.py:871), and
  again later. Harmless.
- **Weight updates:** they call it again (`weight_updater.end_weight_update`). A no-op cost, collective on all ranks
  together.
- **It runs before the quant packing,** which does not matter here (no weights involved).
- **`_replicate_o_proj`** makes exactly the same assumption in U / W, and its all-gathers pass on the rig and in
  tonight's U check.

**`configure_sp` runs in `MuseSpark1xModel.__init__`** (muse_spark.py:1495), so `_sp_config` is final before
`post_load_weights`. Under a non-Marlin SP configuration the warm-up returns at once.

## Which collectives, and why these are enough
- **Every eager SP collective of these trees runs on one NCCL communicator,** the TP group's torch `device_group`
  (V, parallel_state.py: `_all_gather_into_tensor` / `_reduce_scatter_tensor` take PyNccl only while it is enabled,
  i.e. during capture, else `all_gather_single` / `reduce_scatter_single` on `device_group`). That covers:
  - the pipelined qkv sub-gathers (on the side stream);
  - the o_proj reduce-scatter (side);
  - the entry / exit gathers;
  - the routes and expert-input gathers;
  - the expert reduce-scatter.
- **Torch creates it lazily at its first collective** (`init_process_group` is called without `device_id`; Batch 49).
  One all-gather creates it.
- **NCCL's runtime connect** (NCCL ≥ 2.22) sets up the ring channels of an algorithm at its first use; all-gather and
  reduce-scatter both use the ring. The warm-up pays both.
- **Other streams need no new communicator:** in torch 2.14 a non-async collective runs on the calling stream.
- **Not needed in V3:**
  - NVLS is disabled by SGLang (`NCCL_NVLS_ENABLE=0`);
  - there is no all-reduce on `device_group` in the SP path (decode uses custom AR);
  - there is no point-to-point: lending pulls through CUDA IPC, not NCCL.
- **For U / W**, `_replicate_o_proj` already gathers o_proj and runs an `all_to_all_single` probe at load. That creates
  the same communicator and connects the point-to-point channels the all-to-all needs. The warm-up is then redundant
  but harmless.
- **The buffers** (ring channels at 12 MiB per peer and channel class in NCCL 2.30, Batch 45) are now allocated
  before KV sizing, so the pool is sized with them in place rather than squeezed by them mid-run.

## Rig proof (4-rank rig, about 15 min, after the current chain)
- Build `snap-V3W` = snap-V3 + `research/b57/warmup.diff` (a copy of the tree).
- Run the same launch twice, differing only in the tree (`-e128h64`, 8,192-row chunks, prefill graphs to 2,048 rows,
  SP from 1,024 rows):

```bash
cd /home/ubuntu/okc-work/serving/rig
for T in V3 V3W; do
  ./ctl.sh stop > /dev/null 2>&1
  MODEL_SUFFIX=-e128h64 CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=200000 \
    EXTRA_ENV="NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT" LOG=/work/serving/rig/logs/warm-$T.log \
    nohup ./launch.sh 4 5 /work/serving/snap-$T --enable-layernorm-sp --layernorm-sp-min-tokens 1024 > /dev/null 2>&1 &
  sleep 40; ./ctl.sh wait 30000 1500 || { echo "$T launch failed"; continue; }
  docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py record /work/serving/rig/logs/warm-$T.json \
    --lengths 6000,6000 --new 8
  ./ctl.sh stop > /dev/null 2>&1
  python3 - logs/warm-$T.log <<'PY'
import re, sys
lines = open(sys.argv[1]).read().splitlines()
ready = next(i for i, l in enumerate(lines) if "fired up" in l)
first_sp = next(i for i, l in enumerate(lines) if (m := re.search(r"Prefill batch.*#new-token: (\d+)", l)) and int(m.group(1)) >= 4096)
inits = [i for i, l in enumerate(lines) if "Init COMPLETE" in l]
print(sys.argv[1], "Init COMPLETE before ready:", sum(i < ready for i in inits),
      "between ready and the first SP prefill:", sum(ready < i < first_sp for i in inits),
      "after the first SP prefill line:", sum(i > first_sp for i in inits))
PY
done
```

**Pass:**
- V3 shows `Init COMPLETE` lines (one per rank, 4) **after** ready, at the first ≥ 4,096-row prefill.
- V3W shows none there: those 4 lines move before "fired up".
- The first 6,000-row prompt's TTFT on V3W is within noise of the second's. On V3 it is longer by the init time.

**If V3 already shows no Init COMPLETE after ready,** something at startup creates the communicator already. Then drop
the diff.
- The `Prefill batch` line is logged when the batch finishes, so "after the first SP prefill line" can also catch an
  init during that batch. Use both counts.
