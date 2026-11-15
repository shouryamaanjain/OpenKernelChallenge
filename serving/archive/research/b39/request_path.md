# Where a later turn's TTFT goes on the host (Batch 39)

**Scope.** A later turn at 1 user: about 75-80K prompt ids, about 753 new, streamed, judge TTFT later p90 0.165 s
(p50 about 0.15 s, Batch 37).

**Code.** `wt-b/python/sglang` (base 297e54fd + patch-M; none of this path is touched by our patches).

**Labels:**
- V: read in code.
- M-here: measured on this box's CPU (AMD EPYC 7R13, 16 cores, niced, with a rig server busy on the GPU and CPU, so
  medians are noisy; the judge's host CPU is unknown).
- M-judge: the judge's own log.
- E: estimate.

**Scripts** (in `research/b39/`): `bench_api_path.py`, `bench_rust_match.py`, `bench_openai_prompt.py` (+ `.log`).

## Ranked: what can be removed losslessly
**Score scale.** All of these are API-process latency. They add to throughput only at 1 user, where the GPU waits
for the next turn. From 4 users up other users keep the GPU busy, so they buy TTFT only. 1% of 1-user wall is about
+0.14% score (Batch 37: +3% at 1 user = +0.41%). A conversation sends 13 requests of 74-86K ids, so each ms saved
per request is about 0.11% of the 11.85 s 1-user wall.

| # | What | Saved per request at 80K ids | Score | Upstream PR? |
|---|---|---|---|---|
| 1 | **Contract check of `input_ids` at C speed.** `generate_contract_error` walks the ids in Python, `[_expect_int(e) ...]` (`api/v1/api_types.py:938-939`, called from `http_server.py:937`). Equivalent verdict at C speed: `set(map(type, v)) <= {int}` (rejects bool exactly as `_is_int` does) then `array("q", v)` (int64 range, `OverflowError` = the same rejection); fall back to the loop only to build the error message | **7-14 ms** (M-here: 8.8 ms isolated best, about 16 ms inside the FastAPI handler: 26.9 against 11.0 ms with and without it; the fast form 2.0 ms) | +0.10..+0.20% | yes: a "large `input_ids` take 15 ms in the contract gate" fix. `api_types.py` is generated ("the generated decoder is the single source of that judgment"), so the real PR changes the generator's template for repeated int fields; the challenge patch can only change the generated file |
| 2 | **orjson for the request body.** FastAPI parses the body with Starlette's `Request.json()` = stdlib `json.loads` before the endpoint runs | **5.6 ms** (M-here: stdlib 8.6 ms, orjson 3.0 ms at 595 kB) | +0.08% | yes, with care: SGLang already answers with orjson. Pre-parse in a route class or the existing own-parser entry (`serve_generate_request`'s docstring) and fall back to stdlib on an orjson error (NaN/Infinity and ints beyond 64 bits differ). Applies to `/v1/completions` too |
| 3 | **One int64 conversion instead of two.** The `input_ids` PlainValidator builds `array("q", v)` and discards it (`utils/field_validators.py:52`); `_create_tokenized_object` builds it again (`managers/tokenizer_manager.py:1543`); fix 1 would build a third | 1-2 ms (M-here: 1.1 ms each) | +0.02% | marginal; needs a place to carry the array next to the dataclass's list |
| 4 | **Parse + validate + contract in one C pass.** Decode the raw body once into typed objects (pydantic-core `validate_json`, or msgspec into a struct with `input_ids` as raw JSON then `list[int]`), instead of stdlib parse (8.6) + dataclass validation (2.1) + contract (8.8-16) | **17-24 ms** (supersedes 1-3; M-here: pydantic `model_validate_json` of `/v1/completions` with the same 80K ids is 3.6-5.5 ms in total) | +0.25..+0.35% | plausible but bigger: two parsers must keep the contract's error texts |
| 5 | **Scheduler process:** nothing worth doing (all array-based, Rust match 0.04 ms; table below) | <1 ms | - | - |

**Total removable on the host: about 17-24 ms of the about 150 ms.** That is about +0.3% score, and buys TTFT at
every load. The remaining about 120 ms is the scheduler's batch build, the GPU prefill (target + DFlash draft
extend), the overlap scheduler's lag, and the 3-hop output path. The rig run below splits it.

**Caveat: the endpoint.** Patch-G's check showed the harness sends ids, but not which route.
- If it is `/v1/completions` with a token `prompt`, there is no contract check: the API costs about 10 ms (stdlib
  parse 8.6 + pydantic 1.7, M-here) and only fix 2 applies (about 5.6 ms).
- `benchmark/serving.py` (the in-tree analogue) uses `/generate` with `input_ids` for the sglang backends (V,
  `benchmark/serving.py:708, 995`).

## Step by step
| Step | file:line (wt-b/python/sglang/srt unless noted) | Grows with context? | M-here at 80K ids (best / median) | Process | GPU at every load? |
|---|---|---|---|---|---|
| HTTP receive of the 595 kB body (uvicorn, Starlette `Request.body()`) | Starlette | yes (bytes) | not measured in isolation (E < 0.5 ms) | API | no |
| JSON parse for the body parameter (`Request.json()` = stdlib `json.loads`) | FastAPI request handler; cached for the second call | yes | **8.6 / 8.7 ms** (orjson 3.0) | API | no |
| Dataclass validation of `GenerateReqInput`; `input_ids` via `PlainValidator(validate_optional_list_i64_1d_2d)` -> `array("q", v)` (C loop; no pydantic per-element walk, no union trial) | `managers/io_struct.py:177-190`, `utils/field_validators.py:41-81` | yes (C) | **2.1 / 2.1 ms** | API | no |
| Contract check `generate_contract_error(await request.json())` -> `decode_GenerateRequest` -> `decode_TokenIdsOrList` -> `decode_TokenIds`: per-id `_expect_int` -> `_is_int` (two `isinstance`) | `entrypoints/http_server.py:937`, `entrypoints/api_contract.py:12-18`, `api/v1/api_types.py:938-939, 1029-1034, 59-62` | yes (**Python loop**) | **8.8 / 16.0 ms** isolated; **about 16 ms** in the handler | API | no |
| `normalize_batch_and_arguments` | `managers/tokenizer_manager.py:903` | no (checks `v[0]`) | 0.01 ms | API | no |
| `_init_req_state` (stamps `created_time`), request logger (off by default, returns at once) | `tokenizer_manager.py:3798-3845`, `utils/request_logger.py:100` | no | - | API | no |
| `_tokenize_one_request` for ids: no tokenizer, no mm processor for text-only; `_validate_one_request` = `len()` checks | `tokenizer_manager.py:1096-1271, 1307-1380` | no | - | API | no |
| `_create_tokenized_object`: `array("q", input_ids)` + `SamplingParams` | `tokenizer_manager.py:1533-1567` | yes (C) | **1.1 ms** | API | no |
| IPC to the scheduler: msgspec msgpack; the array goes as one raw-bytes ext (`enc_hook`), 640 kB | `managers/io_struct.py:2732-2737`, `utils/msgpack_utils.py:153-157` | yes (memcpy) | 0.05 ms encode, 0.03 ms decode | API -> scheduler | decode: yes, negligible |
| `handle_generate_request`, `Req(...)`: keeps the `array`, no copy | `managers/scheduler.py:2943-`, `managers/schedule_batch.py:1090-1104` | no | - (E < 0.2 ms) | scheduler | yes |
| `init_next_round_input`: `refresh_fill_ids` extends an array (one memcpy-level concat the first time); the full array is passed with a limit "avoiding an O(context) copy per prefill-batch build" | `schedule_batch.py:1680-1730` | yes (memcpy) | E < 0.1 ms | scheduler | yes |
| Prefix match: `UnifiedRadixCache` (FULL + SWA) with **`RustUnifiedTreeCore`** (M-judge: "Tree Core: RustUnifiedTreeCore", "hicache_attached=True"); the key crosses as an int64 buffer, compared in Rust | `mem_cache/unified_radix_cache.py:613-622`, `mem_cache/rust_tree_core/adapter.py:95-100, 763-772` | yes (in Rust) | **0.04 ms** for a 75,753-token key (image's own binding, CPU) | scheduler | yes, negligible |
| Device prefix indices from the matched nodes, `req_to_token` write, extend tensors of the about 753 new ids | `adapter.py:796-798`; `prepare_for_extend` | prefix: GPU copy; new ids: no | E < 1 ms CPU | scheduler | yes |
| HiCache at 1 user: the conversation's KV stays on the GPU (3.6M-token pool), so no load-back; the new pages' host backup is the cache controller's background work | `mem_cache/hybrid_cache/*` | new tokens only | - | scheduler thread | mostly no |
| Prefill forward: breakable graph bucket 768 (<= 2048), replicated path; target + DFlash draft extend | Batch 37 | prefix enters only attention | **E 45-60 ms accounted, about 100-120 ms implied** | GPU | yes |
| Overlap scheduler: the prefill's result is processed after the next batch (first decode step) is built and launched | `managers/scheduler.py` event loop | no | E 1-3 ms | scheduler | yes |
| Output: scheduler -> detokenizer (incremental decode starts from the prompt's last few ids) -> tokenizer manager -> SSE `dumps_json` | detokenizer manager, `tokenizer_manager.py:_handle_batch_output`, `http_server.py:956` | no | E 1-3 ms | 3 processes | no |

So the scheduler process has no O(context) Python left (V): everything is an `array` buffer, a memcpy or Rust. The
O(context) host cost sits in the API process (JSON parse, contract loop, two array builds): about 27-30 ms at 80K
ids here, which is latency, not GPU time.

## For the rig's black-box run (`later_turn_anatomy.py`): timestamps that split TTFT the same way
Launch with **`--enable-metrics`** (and **`--enable-request-time-stats-logging`** for a per-request log line). The
final streamed chunk's `meta_info` then carries (V, `observability/req_time_stats.py:507-533, 1213-1236`;
`tokenizer_manager.py:2515-2518, 2760-2775`):

| Field | Stamped where | Splits off |
|---|---|---|
| client `t_send` -> `request_received_ts` | `_init_req_state` (`created_time = perf_counter()` when the native route leaves `received_time` None) | **HTTP + stdlib JSON parse + dataclass validation + contract check** (all before the endpoint body) |
| `request_received_ts` -> `api_server_dispatch_finish_ts` | after the msgpack send to the scheduler | tokenizer-manager path (array build, sampling params, IPC send) |
| `api_server_dispatch_finish_ts` -> `forward_entry_time` | scheduler, when the request enters a forward batch | IPC receive, `Req`, prefix match, batch build, any wait for a busy GPU |
| `forward_entry_time` -> `prefill_finished_time` | scheduler, when the prefill result is processed | **GPU prefill (target + draft)** plus the overlap scheduler's one-batch lag |
| `prefill_finished_time` -> `first_token_latency` (relative to `request_received_ts`) | tokenizer manager, first output for the request | scheduler -> detokenizer -> tokenizer manager |
| `response_sent_to_client_ts`, client first-chunk time | HTTP layer, client | SSE send |

- Also `queue_time` (scheduler queueing).
- All timestamps are converted from each process's `perf_counter` to wall time, so on one host they are comparable
  to well under 1 ms.
- To time the API-process steps in place: `py-spy record -p <tokenizer-manager pid>` (py-spy is in the container)
  during a few 80K-id turns should show `decode_TokenIds` / `json.decoder` at the shares above.
