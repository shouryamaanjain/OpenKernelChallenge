"""Batch 39: pydantic validation of /v1/completions' CompletionRequest with an 80K-id prompt (the branch the judge
would take if its harness used the OpenAI route with token prompts instead of /generate). CPU only."""
import json
import random
import statistics
import sys
import time

sys.path.insert(0, "/work/serving/wt-b/python")
from sglang.srt.entrypoints.openai.protocol import CompletionRequest  # noqa: E402

rng = random.Random(0)
for n in (10_000, 80_000):
    body = {"model": "m", "prompt": [rng.randrange(0, 200_000) for _ in range(n)], "max_tokens": 220,
            "temperature": 0.0, "stream": True}
    raw = json.dumps(body).encode()
    ts = []
    for _ in range(15):
        t0 = time.perf_counter()
        CompletionRequest.model_validate_json(raw)
        ts.append(time.perf_counter() - t0)
    ts2 = []
    parsed = json.loads(raw)
    for _ in range(15):
        t0 = time.perf_counter()
        CompletionRequest.model_validate(parsed)
        ts2.append(time.perf_counter() - t0)
    print(f"{n} ids: model_validate_json best {1e3 * min(ts):.3f} ms median {1e3 * statistics.median(ts):.3f}; "
          f"model_validate(dict) best {1e3 * min(ts2):.3f} ms")
