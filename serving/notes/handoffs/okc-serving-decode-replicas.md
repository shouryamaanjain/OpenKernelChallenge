---
name: okc-serving-decode-replicas
description: "Nov 16: decode expert replicas (wt-m): design, measured gains per load, validation tools, traps (blind log-probabilities, random-weight amplification, stack arrays, self-killing pkill), memory arithmetic, what is left"
metadata:
  type: project
---

Built Nov 16 2026 (UTC) in `/home/ubuntu/okc-work/serving/wt-m` (base patch-V5; kernel files are the same as W3's). Log: `rig/RESEARCH_LOG.md` entries Nov 16 02:05, 02:55, 03:27. Related: [[okc-serving-expert-lending]], [[okc-serving-route-rows-v2]], [[okc-serving-work-state]].

**Idea.** A decode layer waits for the rank with the most routed experts (7.5 vs a mean of 4.6 at one request). Every rank's expert bank gets R more rows holding copies of other ranks' most routed experts; the expert kernel moves a routed expert to its copy's host when the host would then compute fewer experts than the owner did (one pass over a table in popularity order; every rank derives the same moves from the call's ids and the table).

**Pieces.** Kernel `nvfp4_experts.cuh`: `replica_moves`, `Routed` / `add_rank`, `local_slot`, `bank_row`, `alias_row`; small builds (<= 32 tokens) decide in warp 0 before the first barrier, the wide build after all warps read their ids (masks through `Sched::tm`, fix-up in the count loop); launcher takes banks of 32..36 rows and `replica_table` ([33] int32: count, then `id | host << 8 | row << 16`). Op: `replica_table=None`, `pack_muse_spark_nvfp4_experts(spare_rows=)`. Server: flag `--layernorm-sp-expert-replicas N` (1-4, needs lending), `layers/muse_spark/muse_spark_expert_replicas.py` (`plan_replicas`, `fill` at a layer's first lending pass from lending's host-side route counts, copies through lending's IPC peer views, table written in place so captured decode graphs pick it up).

**Measured (H100, real op, slowest of 8 ranks, table from 8,192 prompt rows).** R = 2: -7.0 / -13.9 / -11.3 / -11.7 us at 1 / 4 / 16 / 32 requests (x0.913 / 0.901 / 0.944 / 0.953); R = 4: -12.3 / -19.0 / -18.2 / -14.9 us (x0.846 / 0.865 / 0.910 / 0.940). Empty-table cost vs the old path +0.2 / +0.4 / ~+0.7 / ~+1.0 us. The move rule and table layout barely matter (CPU study `rig/analysis/decode_replica_rules2.py`); R sets the gain. My estimate on the judge: R = 2 about +2% at 1 and 4 users, R = 4 about +3.5%; score +0.03 (R = 2) to +0.05 (R = 4) with all builds.

**Validation tools (rig).** `tests/experts_replica_check.py` (8 simulated ranks, op with table must be BIT-IDENTICAL to the moves applied by hand on a plain bank; 96 steps pass), `bench/decode_replica_op.py` (off / never / on), `bench/replica_offpath_probe.py` (needs kernel switch REP_PROBE, to be removed before a patch), `tests/replica_real_pair.sh` + shim `RIG_DUMP_VERIFY` / `RIG_LOG_REPLICAS` / `RIG_REPLICA_BREAK=rows|table` + `tests/verify_ring_diff.py`: e2e on 4 ranks passes (first tapped layer: 285 rows differ, largest 4.3e-3; both controls fail at 0.39).

**Traps found.**
- The rig models' decode log-probabilities are uniform to 1e-5 whatever the experts compute: continuations and logprobs are BLIND; a negative control exposed it. Compare hidden states.
- The random-weight models amplify rounding from layer to layer (final hidden states differ by 0.6 for rounding-size causes): judge only the FIRST tapped layer (aux slice 0), as lending's tests do.
- A local array passed by reference into a mask helper landed on the kernel's stack (32 B stack frame in ptxas' line): accumulate scalars instead. Read the "stack frame" figure as well as the spill figures.
- Editing a tree's kernel source while a rig server of that tree is starting mixes kernels between launches: snapshot or wait.
- `pkill -f PATTERN` kills the calling shell when the same command line also contains the plain script name later (exit 144): keep kills in their own command.

**Memory.** 1.7 GB per replica row per rank (60 layers x 28.3 MB), taken before the KV pool is sized; raise `--mem-fraction-static` by 0.012 per row to keep the pool (0.01 = 1.41 GB). With patch-U's flags (0.78, -3.9 GB vs stock) and the layout scratch: R = 2 at 0.81 gives about +0.3 GB over stock; R = 4 does not fit beside the replicated o_proj.

**Left.** Remove REP_PROBE; build on the W3 / W4 line (patch size about +14 KB: fits on W3, needs the rebalancer cut on V5); chain + replica soak; judge check at 4 users against Nov 17's scored rung.
