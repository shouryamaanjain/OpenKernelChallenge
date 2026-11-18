#!/usr/bin/env python3
"""Stage B long-prompt request: source files concatenated up to ~N tokens + a question about one
of them; temperature 0, max_tokens 220, ignore_eos. Run inside okc-real:
    python -I /work/serving/rig/real/longprompt.py --tokens 20000 --name long20k [--run stageB]
The rid rec::<run>::<name>::000 makes the recorder (if enabled) write /nvme/records/<run>/<name>/000/.
"""

CURRENT_DATE = "2026-11-12"  # pinned: the Muse chat template renders the date into the system prompt
import argparse
import json
import os
import time
import urllib.request

FILES = [
    "/sgl-workspace/sglang/python/sglang/srt/models/muse_spark.py",
    "/sgl-workspace/sglang/python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py",
    "/sgl-workspace/sglang/python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py",
    "/sgl-workspace/sglang/python/sglang/srt/speculative/dflash_worker_v2.py",
    "/sgl-workspace/sglang/python/sglang/srt/layers/quantization/marlin_utils_fp4.py",
    "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py",
]
QUESTION = (
    "Above are several Python source files from the SGLang inference engine. In muse_spark.py, "
    "explain step by step what MuseSpark1xMoE._forward_experts does with the hidden states, "
    "the router and the experts module, and why the post-expert norm matters."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=20000)
    ap.add_argument("--name", default="long20k")
    ap.add_argument("--run", default="stageB")
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--port", type=int, default=30100)
    ap.add_argument("--model", default="/nvme/muse")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    parts, n = [], 0
    for path in FILES:
        text = open(path).read()
        ids = tok(text, add_special_tokens=False)["input_ids"]
        take = min(len(ids), args.tokens - n)
        if take <= 0:
            break
        if take < len(ids):
            text = tok.decode(ids[:take])
        parts.append(f"### File: {os.path.basename(path)}\n```python\n{text}\n```\n")
        n += take
    prompt = "".join(parts) + "\n" + QUESTION
    body = {"model": "default", "messages": [{"role": "user", "content": prompt}], "max_tokens": args.max_tokens,
            "temperature": 0, "ignore_eos": True, "chat_template_kwargs": {"current_date": CURRENT_DATE}, "rid": f"rec::{args.run}::{args.name}::000"}
    t0 = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=4 * 3600) as r:
        resp = json.loads(r.read())
    dt = time.time() - t0
    m = resp["choices"][0]["message"]
    print(json.dumps({"name": args.name, "usage": resp.get("usage"), "wall_s": round(dt, 1),
                      "reasoning": m.get("reasoning_content"), "content": m.get("content")}, indent=1))


if __name__ == "__main__":
    main()
