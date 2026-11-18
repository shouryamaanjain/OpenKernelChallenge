# b103: per-request host cost of the chat route vs the token-id routes (CPU only)

Nov 18, 2026. This is a measurement on the H100 box's CPU, inside the judge's image (container `okc-serve`, stock
tree 297e54fd; `serving_chat.py`, `tokenizer_manager.py` and `parallel_prompt_encode.py` match `sglang/` byte for byte).
No GPU was used, no server was started, and no tree was edited.

## Verdict

- **The chat route is expensive.** A later turn costs 170-203 ms of host time (mean 182 ms over turns 2-13) on one
  EPYC 7R13 core. Of that, 148 ms is the full re-encode of the 75-86K-token prompt and 28 ms is a decode of every
  prompt id that this model never uses.
- **An exact cache would remove ~95% of it:** later turns fall to 7.8-9.9 ms. That cache already exists as patch-D's
  two chat files, which I re-ran here: ids are bit-identical on all 13 turns x 7 repetitions.
- **The judge does not use this route.** Patch-D was itself a judge check: 6bbfc56f on Nov 13, at 1 user. Later-turn
  TTFT p90 was 0.189 s, against 0.186 for patch-B (3a88d2c6) and 0.185 for patch-C (86cd9595). If the harness sent chat
  messages, that check would have cut ~170 ms here (~110-170 ms on a faster CPU) per later turn. It cut nothing.
- **Stock's own TTFT also rules out chat.** Stock's later-turn p90 is 0.225 s, and that would have to hold ~180 ms of
  chat host time plus stock's whole GPU prefill.
- **Text is ruled out the same way** (patch-G, Nov 14). So the harness sends token ids.
- **Don't spend another judge run on chat or text tokenization caches.** The unaccounted ~70 ms of later-turn TTFT is
  not re-tokenization.
- **The only route-dependent host cost left is on the ids path:**
  - `/generate` with ids: 13-15 ms per request. 9-10 ms of that is the Python per-element JSON contract check of the
    80K ids.
  - `/v1/completions` with ids: ~3 ms parse plus ~1.4 ms tail.
  - See the last section.

## 1. What runs for a text-only multi-turn chat request (stock, the judge's flags)

The settings that decide the path were read from the harness (`flags` line of the script output) and from judge
startup logs (`rig/logs/a5-final-tp1-checkout.log`):

- **Model and tokenizer:**
  - `is_multimodal = True` (MuseSparkForConditionalGeneration is in `multimodal_model_archs`).
  - The tokenizer comes from `get_processor`. AutoProcessor yields a `TokenizersBackend`, which is reloaded via
    `get_tokenizer`. The result is `transformers.tokenization_utils_tokenizers.TokenizersBackend`, `is_fast=True`, Rust
    `tokenizers` 0.23.2, transformers 5.19.0.
  - `tokenizer_manager.py:635` sets `TOKENIZERS_PARALLELISM=false`, so every encode is single-threaded. The first long
    `parallel_prompt_encode` call detects this, sets `_parallel_ok=False`, and falls back to plain `tokenizer.encode`
    from then on.
- **Templates and parsers:**
  - The architecture defaults give `--chat-template` = the checkpoint's `chat_template.jinja` (an explicit Jinja file),
    and `--reasoning-parser muse` / `--tool-call-parser muse`. `grammar_backend` is xgrammar.
  - `chat_template_name=None`, `python_chat_template=None`, `chat_encoding_spec=None` (no adapter), content format
    `openai`.
  - `_template_turn_grammar()` is False, so there is no per-turn structural tag.
- **Tokenizer properties:**
  - `encode("") == []`, so `_tokenizer_auto_adds_specials=False`. The template writes `bos_token` itself.
  - `_prompt_text_round_trip_is_lossy=False`.
- **Rust and worker paths:**
  - The Rust server and processor are not in play. `sglang_server` is not installed in the image,
    `SGLANG_RUST_SERVER` defaults to False, and the judge env does not set it.
  - `tokenizer_worker_num=1` and `enable_dynamic_batch_tokenizer=False` (defaults), so everything runs in the HTTP
    server process. `_convert_to_internal_request` runs in the default thread executor (`serving_base.handle_request`).

The per-request chain:

1. **FastAPI.** `ORJSONRoute` parses the body with `orjson.loads` (body is 343-393 KB here). Pydantic then validates
   `ChatCompletionRequest`, and `validate_json_request` checks the content-type.
2. **`OpenAIServingChat.handle_request`.**
   1. `_validate_request`.
   2. `_convert_to_internal_request`, which calls `_process_messages` → `_apply_jinja_template`:
      - `msg.model_dump()` for each message, `normalize_assistant_tool_call_arguments`, `_encode_messages` (returns
        None).
      - `deepcopy`, `process_content_for_template_format`, `normalize_tool_content`.
      - `_render_and_encode_chat_template(use_cache=is_multimodal=True)`, which does four things:
        - **cache key:** `orjson.dumps((chat_template, messages, ...))`. This always misses on a new turn.
        - **render:** `tokenizer.apply_chat_template(tokenize=False)` (Jinja).
        - **encode:** `parallel_prompt_encode` → `tokenizer.encode(rendered, add_special_tokens=False)`, serial.
        - **decode:** `tokenizer.decode(prompt_ids)`, then stores (ids, text) in `_chat_template_cache` (LRU).
      - `to_sampling_params`.
      - `_can_reuse_text_only_prompt_ids` is True, so the engine gets **`input_ids`** and the decoded text is thrown
        away.
3. **`TokenizerManager.generate_request`.**
   - `normalize_batch_and_arguments`.
   - `_tokenize_one_request` takes the ids path: no second encode, and no mm processor because the request has no
     media.
   - `_validate_one_request`, then `_create_tokenized_object` (`array("q", ids)`), then `send_pyobj` (pickle) to the
     scheduler.

**Route comparison.**

- **`/generate` with `text`:** FastAPI builds the `GenerateReqInput` dataclass, then `generate_contract_error`, then
  `_tokenize_texts`, which calls `self.tokenizer([text])` (serial, the same cost as the chat encode). Then the same
  tail, but the 330-380 KB `input_text` also rides in the pickle to the scheduler.
- **`/generate` with `input_ids`:** FastAPI/pydantic validates 80K ints. Then `generate_contract_error` →
  `GenerateRequest.from_json_value` → `decode_TokenIds` (`sglang/api/v1/api_types.py:938`) calls `_expect_int` in Python
  once per id. Then normalize, `array("q")`, and pickle.
- **`/v1/completions` with ids:** pydantic `CompletionRequest` (no contract check). `serving_completions` passes the
  list through as `input_ids`. Then the same tail.

## 2-3. Timings

How the numbers were taken:

- **Script:** `research/b103/chat_encode_bench.py`. It uses the server's own objects:
  - the real `OpenAIServingChat` and `TemplateManager.load_chat_template`;
  - the real `TokenizerManager._tokenize_texts`;
  - a FastAPI app on the server's `ORJSONRoute` + `validate_json_request`, driven in-process through ASGI. HTTP time is
    from the ASGI call to handler entry, so it covers routing, body, orjson and pydantic.
- **Sub-timers:** wrappers on `tokenizer.apply_chat_template`, `tokenizer.decode`, `serving_chat.parallel_prompt_encode`
  and `serving_chat.orjson.dumps`. "other" is convert minus those four, plus `_validate_request`.
- **TM tail:** `normalize_batch_and_arguments` + `array("q")` + pickle.
- **Cache handling:** `_chat_template_cache` is cleared before every repetition, because a real new turn never hits it.
- **Checks:** the script asserts that the chat route sends `input_ids` and that its ids equal
  `encode(render(messages))`. The text route's ids are asserted equal too.
- **Conversation:** synthetic, 13 turns, built from SGLang source files as "tool output":
  - a system prompt (~1K tokens);
  - user 1 sized so that the rendered turn-1 prompt is 74,121 tokens;
  - later user messages ~753 tokens and assistant replies ~220 tokens (prose + code).
- **Request payloads** are exactly what `benchmark/serving.py` builds:
  - chat: `max_completion_tokens`, `stream`, `temperature 0`, `ignore_eos`, `stream_options.include_usage`;
  - `/generate`: `text` or `input_ids` + `sampling_params`.

Commands:

```
docker exec -e CUDA_VISIBLE_DEVICES= -w /work/serving/research/b103 okc-serve \
    taskset -c 3 python3 -I chat_encode_bench.py --reps 7 --out results_stock.json
docker exec -e CUDA_VISIBLE_DEVICES= -w /work/serving/research/b103 okc-serve \
    taskset -c 3 python3 -I chat_encode_bench.py --reps 7 --variant patchD --out results_patchD.json
```

Each cell is the median of 7 repetitions in ms, on one pinned core of an AMD EPYC 7R13 (Zen 3). The host was shared:
load average 5-12 from other GPU jobs. The identical `/generate` text tokenize measured 149.5 ms (mean of turns 2-13) in
one run and 181.0 ms in the other, so read absolute values as ±20%. The judge's H200 node has an unknown CPU, perhaps
1.2-1.5x faster per thread.

| turn | msgs | prompt tok | chat http | render | encode | decode | cache key | other | TM tail | **chat total** | patch-D chat total | /generate text total (tokenize) | /generate ids total (http / contract / tail) | /v1/completions ids http |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 74,121 | 0.7 | 1.1 | 136.7 | 26.0 | 0.4 | 0.9 | 1.3 | **167.2** | 183.4 | 140.7 (137.3) | 12.7 (2.9 / 8.6 / 1.2) | 2.8 |
| 2 | 4 | 75,089 | 0.8 | 1.2 | 148.3 | 27.8 | 0.4 | 1.0 | 1.4 | **181.7** | 7.8 | 154.2 (151.9) | 13.1 (3.0 / 8.9 / 1.3) | 2.8 |
| 3 | 6 | 76,053 | 0.8 | 1.3 | 138.7 | 25.6 | 0.4 | 1.0 | 1.3 | **169.9** | 8.1 | 143.6 (139.3) | 13.1 (3.0 / 8.8 / 1.3) | 2.7 |
| 4 | 8 | 77,032 | 0.8 | 1.4 | 139.7 | 26.2 | 0.4 | 1.0 | 1.4 | **171.1** | 8.2 | 142.4 (140.2) | 13.3 (3.0 / 9.0 / 1.3) | 2.8 |
| 5 | 10 | 77,997 | 0.8 | 1.4 | 141.2 | 27.3 | 0.4 | 1.0 | 1.4 | **173.4** | 8.7 | 144.2 (141.9) | 13.4 (3.0 / 9.1 / 1.3) | 2.8 |
| 6 | 12 | 78,956 | 0.8 | 1.5 | 142.1 | 26.8 | 0.4 | 1.1 | 1.4 | **175.2** | 9.2 | 145.5 (143.1) | 13.5 (3.1 / 9.1 / 1.3) | 2.8 |
| 7 | 14 | 79,936 | 0.8 | 1.6 | 145.4 | 27.7 | 0.4 | 1.1 | 1.4 | **178.1** | 9.2 | 146.9 (144.6) | 13.8 (3.1 / 9.3 / 1.4) | 2.8 |
| 8 | 16 | 80,912 | 0.8 | 1.7 | 146.1 | 27.7 | 0.4 | 1.2 | 1.4 | **179.2** | 9.2 | 149.7 (147.1) | 13.9 (3.1 / 9.4 / 1.4) | 2.9 |
| 9 | 18 | 81,880 | 0.9 | 1.7 | 148.9 | 28.4 | 0.4 | 1.2 | 1.4 | **183.7** | 9.6 | 154.3 (151.9) | 14.1 (3.2 / 9.5 / 1.4) | 2.9 |
| 10 | 20 | 82,853 | 0.9 | 1.8 | 149.0 | 28.3 | 0.4 | 1.3 | 1.5 | **185.0** | 9.6 | 153.8 (151.4) | 14.3 (3.2 / 9.7 / 1.4) | 3.0 |
| 11 | 22 | 83,820 | 0.9 | 1.9 | 165.6 | 31.3 | 0.5 | 1.4 | 1.5 | **202.8** | 9.8 | 165.9 (163.4) | 14.7 (3.3 / 9.9 / 1.5) | 3.0 |
| 12 | 24 | 84,781 | 0.9 | 2.0 | 157.0 | 30.6 | 0.4 | 1.4 | 1.5 | **196.3** | 9.9 | 164.0 (161.6) | 14.7 (3.3 / 9.9 / 1.4) | 3.0 |
| 13 | 26 | 85,746 | 0.9 | 2.1 | 154.5 | 29.2 | 0.4 | 1.4 | 1.5 | **189.3** | 9.8 | 159.8 (157.3) | 14.9 (3.3 / 10.0 / 1.5) | 3.0 |

What the table shows:

- **The Jinja render is cheap** (1-2 ms), and so are pydantic parsing of the 26 messages (<1 ms) and the cache-key
  `orjson.dumps` (0.4 ms). Encode (82%) and the unused decode (15%) are the whole chat cost.
- **patch-D variant:** its two chat files were applied to copies of the stock files under `research/b103/patchD/` (blobs
  8dfbff8 / 9bc6f36 = patch-D's post-image) and loaded in place of the stock modules. Its later turns spend 4.1 ms in
  encode: the added-token scan of ~330-380K chars, the ~1K-token new segment, and joining 80K ids. Its ids equal stock's
  on every turn and repetition.
- **Client side** (inside the harness's TTFT clock, not ours to change): `json.dumps` of the body (what aiohttp `json=`
  does) costs 1.4 ms for chat and text, and 4.1 ms for 80K ids.

## 4. What the stock load generators send

`python -m sglang.bench_serving` is a deprecated shim for `sglang.benchmark.serving`.

- `--backend sglang` → `POST /generate`. The payload key is `text` if the prompt is a string and `input_ids` otherwise;
  ids only come with `--tokenize-prompt`, which only this backend allows. Single-turn only.
- `--backend sglang-oai` → `POST /v1/completions` with a text prompt. Single-turn only.
- `--backend sglang-oai-chat` → `POST /v1/chat/completions` with `messages`.
  - This is the only stock multi-turn mode: `MULTI_TURN_BACKENDS = {"sglang-oai-chat", "vllm-chat", "lmdeploy-chat"}`,
    and `wrap_multi_turn_request_func` asserts it.
  - It sends TEXT messages (role/content strings). Every round resends all earlier messages and appends the server's
    `generated_text` as the assistant content, so the server re-renders and re-encodes the whole conversation each
    turn.
  - The in-tree analogue of the judge's workload, `--dataset-name agentic-trace` (220 output tokens per turn), says
    "Use with a chat backend (`--backend sglang-oai-chat`)".

So the stock tool, used as-is for this workload, would hit the chat route. The judge evidence says the judge's harness
does not. It sends ids (patch-G's null result rules out text), so it is a custom client that tracks ids per turn.

## 5. Cache value per route, exactness, and the smallest cache

Host ms per later turn that an exact prefix cache could remove, on this CPU:

| route | stock | with exact cache | removable | judge evidence |
|---|---|---|---|---|
| `/v1/chat/completions` | 182 (170-203) | 9 (patch-D) | ~173 | patch-D check 6bbfc56f: later TTFT p90 0.189 vs 0.186 / 0.185: route not used |
| `/generate` text | 152 (141-166) | ~5-8 (patch-G's design; not re-measured here) | ~145 | patch-G check 36f9c614: no change: route not used |
| `/generate` ids | 14 (13-15) | nothing to cache | 0 | (the remaining candidate) |
| `/v1/completions` ids | ~4.5 (2.9 parse + 1.4 tail; the conversion was not timed and is trivial) | nothing to cache | 0 | (the remaining candidate) |

### Where this tokenizer is not prefix-stable

The pre-tokenizer is an o200k-style Split regex followed by ByteLevel/BPE. That regex has case-class letter runs with
contractions, `\p{N}{1,3}` digit groups, punctuation runs ` ?[^\s\p{L}\p{N}]+[\r\n/]*`, and `\s+(?!\S)` whitespace
lookahead. Because of these, appending text can change the last pre-tokens of a prefix, so the ids of a character
prefix are not a prefix of the ids of the whole.

The rendered text is not even always a prefix of the next turn's text:

- a message's end token is `<|eom|>` or `<|eot|>` depending on the next message's role;
- `Current date` comes from `strftime_now` and changes at midnight;
- `esc()` rewrites content.

So a text-prefix or ids-prefix cache would be inexact.

### What keeps a cache exact

Cut only at added-token matches. Here that means `<|start|>`, `<|message|>`, `<|eot|>` and `<|eom|>` between messages.
All 1,818 added tokens are `<|...|>`, special, non-normalized, and have no lstrip, rstrip or single_word. The normalizer
is None, and the post-processor is ByteLevel, which adds no ids. HF tokenizers splits at added tokens before
pre-tokenization, so each stretch between two of them encodes independently of its context.

Key the cache by that stretch's text. Match added tokens leftmost-longest, as `_alternation` does, and check that no
added token can straddle a cut (`_cuts_at`). The esc() in the template stops "<|" in user content, so content cannot
create cut points that the server would not also create.

Verified:

- ids equal stock's on all 13 turns x 7 repetitions here;
- `rig/tests/tok_cut_fuzz.py` and `tok_cache_fuzz.py` (Nov 13): 0 mismatches.

### Smallest cache

Patch-D's two chat files: `research/b103/patchD/patchD-chat-files.diff`, +61/-21 lines.

- `entrypoints/openai/parallel_prompt_encode.py`:
  - `_added_token_segments(text, pattern, npattern)` (13 lines);
  - `parallel_prompt_encode` sends text through the existing per-tokenizer `_SegmentEncoder` LRU whenever the plan has
    an added-token pattern, before the `_parallel_ok` fallback;
  - budget raised to 1<<24 tokens, entries up to 1<<17;
  - ids stored as `array('i')`.
- `entrypoints/openai/serving_chat.py`: `_media_free_request_reuses_prompt_ids` makes a media-free request that reuses
  ids skip the cache key and the 28 ms decode.

Do not resubmit it: the judge already showed it changes nothing.

## What is left on the ids path (outside this question, for the main thread)

If the harness posts ids to `/generate`, each request (first turns too) spends 9-10 ms in `generate_contract_error`.
That is `decode_TokenIds`: one Python `_expect_int` call per id, run on the event loop, so at 16-32 users it also stalls
streaming. On top of that come 3 ms of pydantic validation and 1.4 ms of normalize, `array("q")` and pickle.

A lossless fast path for a flat list of ints in `decode_TokenIds` would bound the gain at ~8 ms per request on this CPU,
≤ 5% of a 0.155 s later TTFT at 1 user. Example: check `type(e) is int` for every element in a C-level `all()`, then
fall back to the per-element loop for the error message.

If the harness posts to `/v1/completions`, nothing here applies (~4.5 ms total). The rest of the ~70 ms of unaccounted
host time would then be in the scheduler or detokenizer process (prefix match over 80K ids, hicache lookups, request
setup), not in tokenization.

## Files

- `research/b103/chat_encode_bench.py`: the harness (`--variant stock|patchD`, `--reps`, `--turns`).
- `research/b103/results_stock.json`, `results_patchD.json`: medians and minima per turn, plus the path flags.
- `research/b103/probe_tok.py`: tokenizer load path, plan and config probe.
- `research/b103/patchD/`: patch-D's two chat files applied to stock copies, and the filtered diff.
