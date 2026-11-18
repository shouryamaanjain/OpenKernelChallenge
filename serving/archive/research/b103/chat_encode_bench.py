"""CPU timing of the per-request host work of three request routes for a 13-turn
agentic conversation on Muse Spark Open, using the stock server's own code
(container okc-serve, stock tree 297e54fd).

Routes:
  chat      POST /v1/chat/completions with messages (what bench_serving's
            multi-turn mode and the agentic-trace dataset send)
  gen_text  POST /generate with "text" = the rendered chat prompt
  gen_ids   POST /generate with "input_ids"
  cmp_ids   POST /v1/completions with "prompt" = ids (HTTP parse only)

Run (single core, no GPU):
  docker exec -e CUDA_VISIBLE_DEVICES= -w /work/serving/research/b103 okc-serve \
      taskset -c 3 python3 -I chat_encode_bench.py --reps 7 --out results.json
"""

import argparse
import asyncio
import copy
import glob
import json
import os
import pickle
import statistics
import sys
import time
import types
from array import array

os.environ["CUDA_VISIBLE_DEVICES"] = ""

P = "/work/serving/rig/hf/target"
TEMPLATE = P + "/chat_template.jinja"
SRC_ROOT = "/sgl-workspace/sglang/python/sglang/srt"

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--turns", type=int, default=13)
ap.add_argument("--first", type=int, default=74160)
ap.add_argument("--user-later", type=int, default=753)
ap.add_argument("--reply", type=int, default=220)
ap.add_argument("--out", default="results.json")
ap.add_argument("--variant", choices=("stock", "patchD"), default="stock")
args = ap.parse_args()

pc = time.perf_counter


def med(xs):
    return statistics.median(xs) * 1e3


# ---------------------------------------------------------------- server objects
from sglang.srt.server_args import ServerArgs
from sglang.srt.runtime_context import publish, reset_context

reset_context()
publish(
    ServerArgs(
        model_path="dummy",
        tool_call_parser="muse",
        reasoning_parser="muse",
        grammar_backend="xgrammar",
        enable_cache_report=True,
        incremental_streaming_output=True,
        default_chat_template_kwargs=None,
    ),
    role="tokenizer",
)

from sglang.srt.utils.hf_transformers_utils import get_config, get_processor

t0 = pc()
processor = get_processor(P, tokenizer_mode="auto", trust_remote_code=False, revision=None)
from sglang.srt.utils.hf_transformers.common import get_tokenizer_from_processor

tok = get_tokenizer_from_processor(processor)
# tokenizer_manager.py:635 (multimodal model): rayon off for the whole process.
os.environ["TOKENIZERS_PARALLELISM"] = "false"
hf_config = get_config(P, trust_remote_code=False)
print(f"tokenizer {type(tok).__name__} loaded in {pc() - t0:.1f}s", flush=True)

if args.variant == "patchD":
    # The two chat files of patch-D (judged Nov 13, check 6bbfc56f), applied to
    # stock copies under research/b103/patchD by patch(1); blobs 8dfbff8 / 9bc6f36.
    import importlib.util

    import sglang.srt.entrypoints.openai  # noqa: F401  (parent package)

    base = os.path.dirname(os.path.abspath(__file__)) + "/patchD/python/sglang/srt/entrypoints/openai/"
    for name in ("parallel_prompt_encode", "serving_chat"):
        full = "sglang.srt.entrypoints.openai." + name
        assert full not in sys.modules or name == "parallel_prompt_encode", full
        spec = importlib.util.spec_from_file_location(full, base + name + ".py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
    print("variant patchD loaded from", base, flush=True)

from sglang.srt.entrypoints.openai import parallel_prompt_encode as ppe_mod
from sglang.srt.entrypoints.openai import serving_chat as sc_mod
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest, CompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.parser.template_manager import TemplateManager

gen_cfg = json.load(open(P + "/generation_config.json"))


class TM:
    """The attributes of TokenizerManager that OpenAIServingChat reads."""

    def __init__(self):
        self.tokenizer = tok
        self.model_path = "/models/Muse-Spark-Open-816B-A42B-NVFP4"
        self.served_model_name = "default"
        self.model_config = types.SimpleNamespace(
            is_multimodal=True,
            hf_config=hf_config,
            get_default_sampling_params=lambda: {
                k: gen_cfg[k] for k in ("temperature", "top_p", "top_k") if k in gen_cfg
            },
        )
        self.server_args = types.SimpleNamespace()
        self.request_logger = types.SimpleNamespace(log_requests=False, log_requests_level=0)
        self._cfg = dict(tool_call_parser="muse", reasoning_parser="muse", grammar_backend="xgrammar")

    def config_value(self, name):
        return self._cfg[name]


tm = TM()
templates = TemplateManager()
templates.load_chat_template(tm, TEMPLATE, tm.model_path)
chat = OpenAIServingChat(tm, templates)
flags = dict(
    chat_template_name=templates.chat_template_name,
    content_format=templates.jinja_template_content_format,
    python_chat_template=templates.python_chat_template,
    chat_encoding_spec=chat.chat_encoding_spec,
    tokenizer_auto_adds_specials=chat._tokenizer_auto_adds_specials,
    prompt_text_round_trip_is_lossy=chat._prompt_text_round_trip_is_lossy,
    template_turn_grammar=chat._template_turn_grammar(),
    reasoning_detector=type(chat._reasoning_detector).__name__,
    PARALLEL_PROMPT_ENCODE=ppe_mod.envs.SGLANG_PARALLEL_PROMPT_ENCODE.get(),
    PARALLEL_PROMPT_ENCODE_MIN_CHARS=ppe_mod.envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get(),
)
print("flags", flags, flush=True)

# A TokenizerManager shell for its own _tokenize_texts (the /generate text path).
tmx = TokenizerManager.__new__(TokenizerManager)
tmx.tokenizer = tok
tmx.async_dynamic_batch_tokenizer = None
tmx.model_config = types.SimpleNamespace(is_embedding_gemma=False)
loop = asyncio.new_event_loop()

# ---------------------------------------------------------------- conversation
files = sorted(
    f for f in glob.glob(SRC_ROOT + "/**/*.py", recursive=True) if os.path.getsize(f) > 2000
)
corpus_parts = []
for f in files:
    rel = f[len(SRC_ROOT) - len("sglang/srt") :]
    corpus_parts.append(f"$ cat {rel}\n" + open(f, encoding="utf-8").read() + "\n")
corpus = "".join(corpus_parts)
cursor = 0


def ntok(text):
    return len(tok.encode(text, add_special_tokens=False))


def take(target_tokens, head="", tail=""):
    """The next corpus slice, cut at a line end, of about target_tokens tokens."""
    global cursor
    lo, hi = 1, max(64, target_tokens * 8)
    while lo < hi:  # longest slice with <= target tokens
        mid = (lo + hi + 1) // 2
        end = corpus.find("\n", cursor + mid)
        end = len(corpus) if end < 0 else end + 1
        if ntok(head + corpus[cursor:end] + tail) <= target_tokens:
            lo = mid
        else:
            hi = mid - 1
    end = corpus.find("\n", cursor + lo)
    end = len(corpus) if end < 0 else end + 1
    text = head + corpus[cursor:end] + tail
    cursor = end
    return text


SYSTEM = (
    "You are an autonomous software engineering agent working inside a sandboxed "
    "repository checkout. You can read files, run shell commands, edit code and run "
    "tests. Work step by step: inspect the relevant code before changing it, keep "
    "changes minimal, and verify every change by running the project's tests. When "
    "you call a tool, wait for its output before continuing. Report what you changed "
    "and why when the task is done.\n"
) * 6

REPLY_HEAD = (
    "I looked at the output above. The failure comes from the request path in the "
    "tokenizer manager: the prompt is re-tokenized on every turn although its prefix "
    "did not change. Next I will inspect the function that builds the request and run "
    "the focused unit test again.\n\n```python\n"
)


def render(messages):
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, return_dict=False
    )


messages = [{"role": "system", "content": SYSTEM}]
first_head = (
    "The test suite of this repository fails after the last refactor of the serving "
    "layer. Find the cause and fix it. Here are the files I think are relevant:\n\n"
)
# First user message: size it so that the rendered first prompt is ~args.first tokens.
overhead = len(tok.encode(render(messages + [{"role": "user", "content": first_head}]), add_special_tokens=False))
messages.append({"role": "user", "content": take(args.first - overhead, head=first_head)})
conv_turns = []  # per turn: the message list sent
for k in range(args.turns):
    if k > 0:
        reply = take(args.reply, head=REPLY_HEAD, tail="```\n")
        messages.append({"role": "assistant", "content": reply})
        messages.append(
            {"role": "user", "content": take(args.user_later, head="Tool output:\n\n")}
        )
    conv_turns.append(copy.deepcopy(messages))


def chat_payload(msgs):
    # benchmark/serving.py async_request_openai_chat_completions + multi-turn wrapper
    return {
        "model": "default",
        "messages": msgs,
        "max_completion_tokens": args.reply,
        "stream": True,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }


def gen_payload(prompt):
    # benchmark/serving.py async_request_sglang_generate
    return {
        ("text" if isinstance(prompt, str) else "input_ids"): prompt,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": args.reply, "ignore_eos": True},
        "stream": True,
        "lora_path": None,
        "return_logprob": False,
        "return_routed_experts": False,
        "logprob_start_len": -1,
    }


def cmp_payload(prompt):
    return {
        "model": "default",
        "prompt": prompt,
        "max_tokens": args.reply,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }


# ---------------------------------------------------------------- HTTP layer
from fastapi import Depends, FastAPI, Request
from fastapi.responses import Response

from sglang.srt.entrypoints.api_contract import generate_contract_error
from sglang.srt.entrypoints.http_server import ORJSONRoute, validate_json_request

app = FastAPI()
app.router.route_class = ORJSONRoute
MARK = {}


@app.post("/v1/chat/completions", dependencies=[Depends(validate_json_request)])
async def _chat(request: ChatCompletionRequest, raw_request: Request):
    MARK["enter"] = pc()
    MARK["obj"] = request
    return Response()


@app.post("/v1/completions", dependencies=[Depends(validate_json_request)])
async def _cmp(request: CompletionRequest, raw_request: Request):
    MARK["enter"] = pc()
    MARK["obj"] = request
    return Response()


@app.api_route("/generate", methods=["POST", "PUT"])
async def _gen(obj: GenerateReqInput, request: Request):
    MARK["enter"] = pc()
    err = generate_contract_error(await request.json())
    assert err is None, err
    MARK["contract"] = pc()
    MARK["obj"] = obj
    return Response()


async def asgi_post(path, body):
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 30000),
        "app": app,
    }
    done = False

    async def receive():
        nonlocal done
        if not done:
            done = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.sleep(3600)

    status = {}

    async def send(msg):
        if msg["type"] == "http.response.start":
            status["code"] = msg["status"]

    MARK.clear()
    t0 = pc()
    await app(scope, receive, send)
    t1 = pc()
    assert status.get("code") == 200, (path, status)
    return t0, t1


def http(path, body):
    t0, t1 = loop.run_until_complete(asgi_post(path, body))
    parse = MARK["enter"] - t0
    contract = MARK["contract"] - MARK["enter"] if "contract" in MARK else 0.0
    return parse, contract, MARK["obj"]


# ---------------------------------------------------------------- chat sub-timers
T = {}


def timed(name, fn):
    def w(*a, **k):
        s = pc()
        try:
            return fn(*a, **k)
        finally:
            T[name] = T.get(name, 0.0) + pc() - s

    return w


tok.apply_chat_template = timed("render", tok.apply_chat_template)
tok.decode = timed("decode", tok.decode)
sc_mod.parallel_prompt_encode = timed("encode", sc_mod.parallel_prompt_encode)
_orjson = sc_mod.orjson
sc_mod.orjson = types.SimpleNamespace(
    dumps=timed("cache_key", _orjson.dumps), loads=_orjson.loads, JSONDecodeError=_orjson.JSONDecodeError
)


def tm_normalize(obj):
    s = pc()
    obj.normalize_batch_and_arguments()
    return pc() - s


def tm_tail(ids, text_for_pickle=None):
    """TokenizerManager work common to all routes once ids exist: the array('q')
    copy in _create_tokenized_object and the pickle that send_pyobj does."""
    s = pc()
    arr = array("q", ids)
    pickle.dumps({"input_ids": arr, "input_text": text_for_pickle}, protocol=pickle.HIGHEST_PROTOCOL)
    return pc() - s


# ---------------------------------------------------------------- warm-up
warm_req = ChatCompletionRequest(**chat_payload(conv_turns[0]))
chat._convert_to_internal_request(warm_req, None)  # sets ppe _parallel_ok on the first long prompt
print("parallel_prompt_encode _parallel_ok after first request:", ppe_mod._parallel_ok, flush=True)
loop.run_until_complete(tmx._tokenize_texts("warm up"))

# ---------------------------------------------------------------- measure
results = []
from collections import OrderedDict

seg_enc = ppe_mod._segment_encoder_for(tok) if args.variant == "patchD" else None
if seg_enc is not None:  # the conversation starts cold
    seg_enc.cache.clear()
    seg_enc.cached_tokens = 0
for k, msgs in enumerate(conv_turns):
    body_chat = json.dumps(chat_payload(msgs)).encode()
    rendered = render(msgs)
    ids_ref = tok.encode(rendered, add_special_tokens=False)
    body_text = json.dumps(gen_payload(rendered)).encode()
    body_ids = json.dumps(gen_payload(ids_ref)).encode()
    body_cmp_ids = json.dumps(cmp_payload(ids_ref)).encode()
    R = {k2: [] for k2 in (
        "chat_http", "chat_validate", "chat_convert", "render", "encode", "decode", "cache_key",
        "chat_other", "chat_tm_tail", "chat_total",
        "text_http", "text_contract", "text_tokenize", "text_tm_tail", "text_total",
        "ids_http", "ids_contract", "ids_tm_tail", "ids_total",
        "cmp_ids_http",
        "client_dumps_chat", "client_dumps_text", "client_dumps_ids",
    )}
    if seg_enc is not None:  # turns 1..k-1 were encoded before turn k arrives
        snap = (OrderedDict(seg_enc.cache), seg_enc.cached_tokens)
    for rep in range(args.reps):
        if seg_enc is not None:
            seg_enc.cache, seg_enc.cached_tokens = OrderedDict(snap[0]), snap[1]
        # --- chat route
        parse, _, req = http("/v1/chat/completions", body_chat)
        s = pc()
        assert chat._validate_request(req) is None
        v = pc() - s
        chat._chat_template_cache.clear()  # a new turn never hits it
        T.clear()
        s = pc()
        adapted, _ = chat._convert_to_internal_request(req, None)
        conv = pc() - s
        assert adapted.input_ids is not None and adapted.text is None, "chat did not reuse ids"
        assert list(adapted.input_ids) == ids_ref, "chat ids differ from encode(render)"
        tail = tm_normalize(adapted) + tm_tail(adapted.input_ids)
        R["chat_http"].append(parse)
        R["chat_validate"].append(v)
        R["chat_convert"].append(conv)
        for n in ("render", "encode", "decode", "cache_key"):
            R[n].append(T.get(n, 0.0))
        R["chat_other"].append(conv - sum(T.get(n, 0.0) for n in ("render", "encode", "decode", "cache_key")))
        R["chat_tm_tail"].append(tail)
        R["chat_total"].append(parse + v + conv + tail)
        # --- /generate text
        parse, contract, obj = http("/generate", body_text)
        norm = tm_normalize(obj)
        s = pc()
        ids_t, _ = loop.run_until_complete(tmx._tokenize_texts(obj.text))
        tt = pc() - s
        assert list(ids_t) == ids_ref, "text route ids differ"
        tail = norm + tm_tail(ids_t, obj.text)
        R["text_http"].append(parse)
        R["text_contract"].append(contract)
        R["text_tokenize"].append(tt)
        R["text_tm_tail"].append(tail)
        R["text_total"].append(parse + contract + tt + tail)
        # --- /generate ids
        parse, contract, obj = http("/generate", body_ids)
        tail = tm_normalize(obj) + tm_tail(obj.input_ids)
        R["ids_http"].append(parse)
        R["ids_contract"].append(contract)
        R["ids_tm_tail"].append(tail)
        R["ids_total"].append(parse + contract + tail)
        # --- /v1/completions ids (parse only)
        parse, _, obj = http("/v1/completions", body_cmp_ids)
        R["cmp_ids_http"].append(parse)
        # --- client-side serialization (aiohttp json= uses json.dumps)
        s = pc(); json.dumps(chat_payload(msgs)); R["client_dumps_chat"].append(pc() - s)
        s = pc(); json.dumps(gen_payload(rendered)); R["client_dumps_text"].append(pc() - s)
        s = pc(); json.dumps(gen_payload(ids_ref)); R["client_dumps_ids"].append(pc() - s)
    row = {
        "turn": k + 1,
        "n_messages": len(msgs),
        "prompt_tokens": len(ids_ref),
        "rendered_chars": len(rendered),
        "body_bytes": {"chat": len(body_chat), "gen_text": len(body_text), "gen_ids": len(body_ids)},
        "ms": {n: round(med(v), 2) for n, v in R.items()},
        "ms_min": {n: round(min(v) * 1e3, 2) for n, v in R.items()},
    }
    results.append(row)
    m = row["ms"]
    print(
        f"turn {k+1:2d} tok {len(ids_ref):6d} | chat total {m['chat_total']:7.1f} "
        f"(http {m['chat_http']:.1f} render {m['render']:.1f} encode {m['encode']:.1f} "
        f"decode {m['decode']:.1f} key {m['cache_key']:.1f} other {m['chat_other']:.1f} tail {m['chat_tm_tail']:.1f}) "
        f"| text {m['text_total']:6.1f} (tok {m['text_tokenize']:.1f}) | ids {m['ids_total']:5.1f} "
        f"| cmp-ids http {m['cmp_ids_http']:.1f}",
        flush=True,
    )

json.dump({"flags": {k: str(v) for k, v in flags.items()}, "reps": args.reps, "turns": results},
          open(args.out, "w"), indent=1)
print("wrote", args.out)
