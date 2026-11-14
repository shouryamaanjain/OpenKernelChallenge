E19 reasoning (2) check: hole = the recovery path is a crash, not an NCCL fallback.
- triton_symm_mem_ag.py:523-554 _build: any exception before/inside symm_mem.rendezvous (337) -> that rank returns None
  -> __call__ falls to tensor_model_parallel_all_gather (519-521), enqueued async on its GPU; peers sit in the store
  (CPU) inside rendezvous.
- Store timeout = torch default for the group (dist_timeout unset: fields/parallel.py:29-31 -> torch default, >= 600 s,
  INFERRED from torch defaults); scheduler watchdog = 300 s (arg_groups/fields/device.py:66-69; utils/watchdog.py
  _watchdog_once -> SIGQUIT to parent). The watchdog fires first -> server dies; the "peers time out, return None,
  all on NCCL" branch is never reached.
- Mixed-path variant: a rank failing inside rendezvous AFTER peers completed (e.g. multicast bind on one GPU)
  -> peers on multimem kernel spinning on signal pads, that rank on NCCL -> GPU hang -> same watchdog crash.
- Exposure equals stock's lazy logits gatherer + custom AR v2 multicast init (same symm_mem calls); homogeneous node;
  so: no change, just know the signature: 300 s stall then "watchdog timeout" + py-spy dump showing rendezvous/store.

Part C own reads (VERIFIED by reading wt-next):
- eplb_manager.py:89-94 generator: N yields then rebalance -> fires on counted pass N+1, 2N+1, ...
- model_runner.py:1897-1898 + expert_distribution.py:81-131: swap -> only target EXTEND (not verify) passes with
  extend_num_tokens >= 4096 are recorded AND counted; draft runner has no manager (model_runner.py:786-797).
- expert_distribution.py:391-395 dump_record resets the window each rebalance; :1019-1025 first dump empty_cache + world
  all_reduce of counts.
- eplb_manager.py:117-121,182-187: synchronize before and after; "time=" only when layers_per_chunk is None (default).
  :115 "rebalance start" printed before utilization check (:227-240, default threshold 1.0 => never skips).
- updater.py:57-59 first update empty_cache; :148/181-182 temp buffers = empty_like of the whole layer's local expert
  tensors (expert_weights(): w13 packed, w2 packed, 2 global scales, 2 input scales; muse_spark_fp4_moe.py:554-564).
  Size: config moe_hidden_size 4096 / moe_intermediate_size 4096 (VERIFIED rig/models/muse-L5/config.json) ->
  ~27-28 MB per expert (log: 28.3 MB/slot) x 32 = ~0.9 GB per rank. Team's "+1.0 GB for the rebalancer" holds.
  (An earlier draft of this note used hidden 8192 and got 1.7 GiB: wrong.)
