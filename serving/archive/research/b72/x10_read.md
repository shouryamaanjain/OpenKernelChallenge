# Batch 72 job 2: X10 composition

**X10:** `patch-X10.diff` 5f4b76d2fc7e59f6 (401,312 B, 38 files), snap-X10 / wt-x. **X9** is now 6338503e3ae7696e
(396,953 B).

## Composition (V, file compares)

**X10 against X9 changes exactly four files:**

| File | Compared with | Result |
|---|---|---|
| `kernels/ops/attention/muse_spark_qk_norm_rope_store.py` | snap-V9 | byte-identical (`FusedQKNorm.warm_up`) |
| `kernels/ops/moe/muse_spark_routing_jit.py` | snap-V9 | byte-identical (`load_kernels`) |
| `srt/models/muse_spark.py` | V8 → V9 | the X9 → X10 change is the same hunk (`prepare_before_cuda_graph_capture`), only at a different line offset (1981 against 1973) |
| `srt/layers/layernorm_sp.py` | `research/b69/trim/layernorm_sp.trim2.py` | trim2 plus V9's warm-up: `_WARM_UP_SHARD_ELEMENTS`, the two-size loop with all-gather / reduce-scatter / all-reduce. **Without** the `_collective_stream(device)` line (V9 has it; the trim removed the function). No other difference. |

**The rest equals X9:**
- `engine.py` (V8's eager block);
- the replica module, byte-identical to my table v2;
- the replica call site;
- the replica bank allocation;
- the help text (no "the most routed" left).

**The parity defect is inherited.** X10's `warm_up` is V9's. `fix/warmup_parity.wt-w.diff` applies to wt-x as well
(`git apply --check`).

**Memory against V8 (E):** X10's large-message collective warm-up makes NCCL allocate its connection buffers at load,
before the pool is sized. So X10's pool is that much smaller than V8's at the same mem-fraction (well under 1 GB), and
the peak is unchanged. The 0.780 / 0.755 arithmetic of b71 stands; add nothing for it.

## Patches and memory settings

- X10 runs at mem-fraction 0.780 with R = 4 and 0.755 with R = 2, with T; R = 4 also with the host tier kept.
- V9: `patch-V9.diff` d4282a69e70e7973.
- X9's earlier hash 914a160d no longer matches `patch-X9.diff`, which changed after the help-text fix.
