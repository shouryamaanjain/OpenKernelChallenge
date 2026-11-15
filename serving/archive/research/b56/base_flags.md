# Batch 56 job 2: the judge's base launch line, flag by flag (RULES.md:72-80; resolved args from `rig/logs/judge-b85da425.startup.log`)

**Scope.** Each flag with what it does on this workload in this tree, whether changing it is lossless, and the
verdict. Flags `serving/flags` lists as fixed, and items RESEARCH_LOG lists as closed, are marked and skipped.

**Labels:** V = source or log; E = estimate.

| Judge flag | Per request / chunk / step | Fixed? | Lossless to change? | Verdict |
|---|---|---|---|---|
| `--tp-size 8 --ep-size 8` | the layout every patch is built for (32 local experts per rank, the kernels' `NUM_LOCAL_EXPERTS`) | no | n/a | keep |
| `--quantization modelopt_fp4` | weights | **fixed** | | |
| `--moe-runner-backend marlin` | selects the Marlin family, under which our expert kernel, SP gathering and lending live (`muse_spark.py:1485`) | no | n/a | keep |
| `--mem-fraction-static 0.85` | KV pool and graph memory; ours 0.73 / 0.78 for the memory gate | no | yes | set per patch (done) |
| `--speculative-algorithm DFLASH`, `--speculative-draft-model-path` | the drafter | rules / **fixed** | | |
| `--speculative-num-draft-tokens 8` | block length | no | yes | **closed** (16 slower; shorter adaptive blocks closed) |
| `--speculative-draft-attention-backend fa4` | the drafter's attention: 5 layers, non-causal block of 8 over a 2,048 window. Per decode step (bs x 8 queries) and per prefill chunk (context KV) | no | outputs yes (greedy target verify); acceptance could move by a hair | see note 1: ≤ +0.3% (E), rig-measurable |
| `--mm-feature-transport cpu` | multimodal feature transport; read only by multimodal processors / VMM transport (V: grep) | no | yes | no cost on text |
| `--enable-hierarchical-cache --hicache-size 160` | host KV tier, write-through every prefilled token | no (only `--hicache-storage-*` is fixed) | yes | **job 1:** `--no enable-hierarchical-cache` |
| `--chunked-prefill-size 16384` | chunk size | no | yes | **closed** (larger chunks about 0.5%) |
| `--context-length 131072` | | **fixed** | | |
| `--enable-cache-report` | | **fixed** | | |
| `--incremental-streaming-output` | | **fixed** | | |
| `--random-seed 1234` | RNG seeds; greedy decoding: no runtime effect | no | yes | none |
| `--max-running-requests 32`, `--cuda-graph-max-bs-decode 32` | | **fixed** | | |
| env `SGLANG_TIMEOUT_KEEP_ALIVE=1800`, `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` | HTTP keep-alive, context override | env, not a flag | | no runtime cost |

**Resolved defaults the judge does not set and that are not fixed** (V: the server_args line, cut at 2,000 chars in
the log; the rest from `arg_groups/fields`):
- **`--tokenizer-worker-num 1`:** Batch 55, ≤ +0.3%, crash risk untested.
- **`--schedule-policy fcfs`:** Batch 55, about 0 (all first turns arrive at once at 32 users).
- **`--disable-overlap-schedule false`:** keep. Overlap hides the scheduler's per-chunk work (including job 1's write
  loop) behind the next forward.
- **`--page-size 1`:** our verify-attention kernel needs page size 1. Keep.
- **`--num-continuous-decode-steps 1`:** no reader in this tree (V). Inert.
- **`--scheduler-recv-interval 1`:** one ZMQ poll per scheduler iteration (`recv_skipper.py`). Tens of us, overlapped.
  Inert.
- **`--stream-interval 1`:** Batch 55, skip (decode GPU busy is already 97-98%; first-token timing risk).
- **`--schedule-conservativeness 1.0`, `--max-prefill-tokens 16384`, `--prefill-max-requests None`:** not binding.
  The KV pool is not the constraint, and the slot gate shapes the batches.
- **`--decode-log-interval 40`, `--enable-metrics false`:** one log line per 40 steps. Inert.
- **`--attention-backend` (resolved fa3):** the target's attention; our verify kernel hooks the FA3 path. Keep.

**Note 1: the drafter's attention backend.**
- The startup log's "Draft metadata glue graph off: the attention backend declares no host-free draft prep" is NOT
  fixable by switching backends. In this tree only the DeepSeek-V4 backend implements `glue_draft_metadata`
  (`base_attn_backend.py:112`, `deepseek_v4_backend.py:1401`; V).
- What a switch could buy is the drafter's attention kernel time itself, in tens of us per step against 11-30 ms steps.
  `fa3` (the target's backend) and `flashinfer` (the DFLASH fallback in `speculative_hook.py:887-930`) are the
  candidates.
- Measure on the one-rank rig (decode-step anatomy, draft part). Expected ≤ +0.3% at 1 user,
  less at 32.

**Bottom line: nothing on the base line besides the host tier costs measurable time on this workload.** The only
other candidate is the drafter's attention backend, a rig question worth ≤ 0.3%.
