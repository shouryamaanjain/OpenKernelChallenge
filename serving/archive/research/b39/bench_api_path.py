"""Batch 39: CPU micro-benchmarks of the API-server steps of a /generate request carrying input_ids. CPU only.

Run inside the judge-image container, GPU hidden, niced:
  docker exec -e CUDA_VISIBLE_DEVICES= -e PYTHONPATH=/work/serving/wt-b/python okc-serve \
      nice -n 19 /opt/sglang/bin/python -I /work/serving/research/b39/bench_api_path.py
(-I drops PYTHONPATH, so the script re-adds it.)
Times are best-of-N wall times on THIS host's CPU; the judge's host CPU is unknown.
Steps (file:line in wt-b/python/sglang/srt):
  1 json.loads of the body (Starlette Request.json, called by FastAPI for the body param)
  2 FastAPI's validation of the GenerateReqInput dataclass (pydantic TypeAdapter on the parsed dict;
    input_ids goes through the PlainValidator validate_optional_list_i64_1d_2d -> array("q", v))
  3 generate_contract_error(body) (entrypoints/http_server.py:937; api/v1/api_types.py decode_TokenIds:
    a Python loop of _expect_int per id)
  4 obj.normalize_batch_and_arguments() (tokenizer_manager.py:903)
  5 array("q", input_ids) in _create_tokenized_object (tokenizer_manager.py:1543)
  6 msgpack encode + decode of the tokenized request's ids (array -> raw bytes ext; managers/io_struct.py:2732)
  7 end to end: a minimal FastAPI app with the same endpoint signature driven in-process (httpx ASGI transport)
"""
import asyncio
import json
import os
import random
import statistics
import sys
import time
from array import array

sys.path.insert(0, os.environ.get("WT_B_PYTHON", "/work/serving/wt-b/python"))

import msgspec  # noqa: E402
import orjson  # noqa: E402

from sglang.api.v1.api_types import GenerateRequest  # noqa: E402
from sglang.srt.entrypoints.api_contract import generate_contract_error  # noqa: E402
from sglang.srt.managers.io_struct import GenerateReqInput, msgpack_decode  # noqa: E402
from sglang.srt.utils.msgpack_utils import enc_hook, ext_hook  # noqa: E402


def best(fn, n=15):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts) * 1e3, statistics.median(ts) * 1e3


class _IdsOnly(msgspec.Struct):
    input_ids: array


def main():
    import platform

    print(f"python {platform.python_version()}, cpu: {platform.processor() or platform.machine()}; "
          f"cores {os.cpu_count()}")
    try:
        with open("/proc/cpuinfo") as f:
            model = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
        print("cpu model:", model)
    except Exception:
        pass
    import pydantic

    print("pydantic", pydantic.VERSION, "msgspec", msgspec.__version__, "orjson", orjson.__version__)
    rng = random.Random(0)
    adapter = pydantic.TypeAdapter(GenerateReqInput)
    enc = msgspec.msgpack.Encoder(enc_hook=enc_hook)
    dec = msgspec.msgpack.Decoder(_IdsOnly, ext_hook=ext_hook)
    for n in (10_000, 40_000, 80_000):
        ids = [rng.randrange(0, 200_000) for _ in range(n)]
        body = {"input_ids": ids, "sampling_params": {"max_new_tokens": 220, "temperature": 0.0,
                                                       "ignore_eos": True}, "stream": True}
        raw = json.dumps(body).encode()
        rows = {}
        rows["1 json.loads (stdlib)"] = best(lambda: json.loads(raw))
        rows["1b orjson.loads (for comparison)"] = best(lambda: orjson.loads(raw))
        parsed = json.loads(raw)
        rows["2 pydantic dataclass validation"] = best(lambda: adapter.validate_python(parsed))
        rows["3 generate_contract_error"] = best(lambda: generate_contract_error(parsed))
        # A C-speed check with the same verdict for a flat id list: every element's type is exactly int (bool
        # excluded, as _expect_int does) and the value fits int64 (the contract's i64).
        rows["3b type-set + array('q') check (alternative)"] = best(
            lambda: (set(map(type, ids)) <= {int}) and array("q", ids))

        def norm():
            o = adapter.validate_python(parsed)
            o.normalize_batch_and_arguments()

        t_norm = best(norm)
        t_val = rows["2 pydantic dataclass validation"]
        rows["4 normalize_batch_and_arguments (net)"] = (t_norm[0] - t_val[0], t_norm[1] - t_val[1])
        rows["5 array('q', list)"] = best(lambda: array("q", ids))
        arr = array("q", ids)
        payload = enc.encode(_IdsOnly(input_ids=arr))
        rows["6 msgpack encode (ids as raw bytes)"] = best(lambda: enc.encode(_IdsOnly(input_ids=arr)))
        rows["6b msgpack decode"] = best(lambda: dec.decode(payload))
        print(f"\n== {n} ids, body {len(raw) / 1e3:.0f} kB, msgpack {len(payload) / 1e3:.0f} kB")
        for k, (b, m) in rows.items():
            print(f"  {k:52s} best {b:7.3f} ms  median {m:7.3f} ms")
        e2e = end_to_end(raw)
        if e2e:
            print(f"  {'7 FastAPI endpoint in-process (validation + contract)':52s} best {e2e[0]:7.3f} ms  median "
                  f"{e2e[1]:7.3f} ms")
            e2e0 = end_to_end(raw, contract=False)
            print(f"  {'7b same endpoint without the contract check':52s} best {e2e0[0]:7.3f} ms  median "
                  f"{e2e0[1]:7.3f} ms")


def end_to_end(raw: bytes, contract: bool = True):
    try:
        import httpx
        from fastapi import FastAPI, Request
    except Exception as e:  # pragma: no cover
        print("  (FastAPI end-to-end skipped:", e, ")")
        return None
    app = FastAPI()

    @app.post("/generate")
    async def gen(obj: GenerateReqInput, request: Request):
        if contract:
            err = generate_contract_error(await request.json())
            assert err is None, err
        obj.normalize_batch_and_arguments()
        return {"ok": True}

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            headers = {"content-type": "application/json"}
            ts = []
            for _ in range(12):
                t0 = time.perf_counter()
                r = await client.post("/generate", content=raw, headers=headers)
                ts.append(time.perf_counter() - t0)
                assert r.status_code == 200, r.text[:200]
            return min(ts) * 1e3, statistics.median(ts) * 1e3

    return asyncio.run(run())


if __name__ == "__main__":
    main()
