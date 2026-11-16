# Batch 79 job A: CE3 delta review (`released`, the load loop's barriers, the rig shim anchors)

**Tree:** snap-CE3 = wt-ce (`patch-CE3.diff` 5c8bcad399f0bf7c, 392,447 B). Reviewed the delta over CE2 only:
- `_PulledGather.released` + `_release_outboxes()`;
- keyword-only `_pulled_gather_matmul` / `_pulls_gather`;
- the `is_compiling` refusal;
- the eligibility raise and `empty_cache` in `prepare_pulled_gather`;
- the hook's positive-prefill-size check;
- `_log_pulled_gather_times`.

`sp.py` = `python/sglang/srt/layers/layernorm_sp.py` in snap-CE3.

## Real findings

### 1. (Judge) The load lines will not be in the judge's startup log

**What the judge keeps (M):**
- `result.startup_log` of every saved judge JSON (`rig/logs/judge-*.json`, 20 runs Nov 12-16) is `truncated: true`.
- It keeps the first ~8 KB (66 lines) and the last ~24 KB (166-199 lines) of a 113-136 KB log, with "… N lines elided …"
  between them. `judge-<id8>.startup.log` (from `okc serve status --log`) is the same text in a box view.
- In the three Nov 16 runs (b1e617ef, e4fc66f2, da946602) the tail starts at the first "Config file not found …" line,
  after weight loading and KV sizing, just before CUDA-graph capture.

**Where the CE3 lines are logged (R + M):**
- `warm_up_collectives` ("SP collectives of …") and `_log_pulled_gather_times` ("SP g of …") log during weight loading:
  `post_load_weights`, before "Load weight end" (rig: `rig/logs/sppair-tp4-e128h64-plCE2/server-b.log:106-121`).
- On the 4-rank rig, the "SP collectives" line is 44.5 KB before "Application startup complete", and even "Capture
  target prefill CUDA graph begin" is 33.6 KB before it (`sppair-tp4-e128h64-plCE3/server-a.log`). Eight ranks log
  more.
- So on the judge both groups of lines fall in the elided middle: near certainty (E).

**Fix:** re-emit one compact line late enough to land in the last ~20 KB.
- At load, gather each rank's timings to TP0 (`torch.distributed.all_gather_object` on `cpu_group`, one call).
- Log the min across ranks again from TP0 at a late point. The target-verify CUDA-graph capture is ~10-15 s before
  ready and inside the judge's tail in every Nov 16 log. A one-time log at the model's first `TARGET_VERIFY`
  forward while capturing is enough, since Python runs once at capture.
- Keep the format `"... SP g of 2048 rows per rank: all-gathered A ms; pulled with 1 / 2 / 7 copies in flight B / C /
  D ms; its copies E ms, its GEMMs F ms"`, with anything after a space at the end. Same for one "SP collectives of …"
  line.

### 2. (Rig only) `RIG_LOG_PULL` now counts the load-time calls

**What changed:**
- The shim's counter edit is anchored in `_pulled_gather_matmul` (`rig/shim/sitecustomize.py:217-222`).
- CE3's `_log_pulled_gather_times` calls `_pulled_gather_matmul` 3 counts × 2 calls × 2 sizes = 12 times at load. So the
  "rig: pulled qkv gathers 1" and "… 10" lines appear during load, before any forward.
- `chain_pull.sh` step "1 path" greps the last such line. If forwards never took the pulled path, it still shows "10",
  which would wrongly look like evidence of the path.

**Fix:** anchor the counter at the forward's call site in `column_parallel_g_matmul`. For example, replace
```
    if _pulls_gather(linear=linear, shard=input_parallel, bias=bias):
```
with the same line plus the counter lines indented one more level. Or start counting at 13. Either way, read a count
above 12 as evidence.

**The three edits still apply** (each anchor matches exactly once in snap-CE3): `RIG_PULL_BREAK`'s copy line, the
counter's two anchors. `RIG_PULL_BREAK` does not touch the load-time `copies()` (different text,
`pulled.outboxes[peer][: shard.numel()]`), which is right.

### 3. (Minor) `empty_cache()` does not guarantee the outbox its own segment

`sp.py:321-323`: `empty_cache` releases only fully free segments. A partly used segment with ≥ 32 MiB free can still
serve `new_zeros`. The comment claims more than the code guarantees. A private `torch.cuda.MemPool` would guarantee
it. The impact is small: the KV pool may lose part of one cached segment.

## Checked, no finding

### `released` is rank-symmetric on every path (R)

**Where it changes:**
- Set by `_release_outboxes()` in `_all_gather_into` (`sp.py:172`), `_reduce_scatter_into` (`:177`) and
  `_all_to_all_matmul_into` (`:545`).
- Cleared by `_pulled_gather_matmul` after the fence (`:430`). The fence itself calls
  `tp_group.all_gather_into_tensor` directly, so it does not release, which is correct.
- Every SP collective the Muse forward issues goes through those three: the o_proj reduce-scatter / all-to-all, the
  expert-input and routes gathers, the expert-output reduce-scatter, the taps and exit gathers (`muse_spark.py:593`,
  `1038`, `1127`, `1158`, `1188`, `1610`, `1618`; `logits_processor.py:564`).
- Every rank runs the same layer code, so the flag changes in lockstep.

**Capture and replay:**
- During breakable-graph capture the eager wrappers run the stub, so `released` keeps its value.
- `_pulls_gather` refuses while capturing anyway (`:467`).
- At replay the break functions run the real collectives and set `released` again. Nothing on replay reads it.

**A forward whose first layer falls back:** only a too-large shard does, the same on every rank. Its
`sp_exit_gather` releases. `released` is True at every forward's start, because each pulled gather is followed in its
own layer by the o_proj collective.

**The load loop leaves it True:** `:403` after every call, and the dataclass default is True (`:284`).

### The load loop is safe (R)

- Every timed call (all-gathered, pulled 1 / 2 / 7, copies, GEMMs; two calls each, two sizes) ends with
  `torch.cuda.synchronize()` and then a CPU barrier on `cpu_group` (`:396-403`).
- A rank enters the next call, and so its next outbox write, only after every rank's last call finished on its GPU,
  including its reads of the peers' outboxes.
- `copies()` reads the outboxes on the main stream without a fence. No outbox is written during it, and the
  surrounding barriers order it.
- The timings exclude the barrier (`:396-400`).
