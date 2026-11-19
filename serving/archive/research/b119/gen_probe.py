"""b119: one plain greedy /generate request (2,000 random prompt tokens, 96 new) against a running rig server whose
ranks dump their drafts (B119_DRAFTS); prints the verify rows of this request and how many proposed seven times
the fixed simulated token 100 (= substituted, in a fixed-token simulated-acceptance run).
    python3 gen_probe.py DRAFTS_DIR [--port 30000]"""
import json
import random
import struct
import sys
import time
import urllib.request

import numpy as np

d = sys.argv[1]
port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 30000


def records():
    data, out, i = open(f"{d}/rank0.bin", "rb").read(), [], 0
    while i + 4 <= len(data):
        (k,) = struct.unpack_from("<i", data, i)
        if i + 4 + 8 * k > len(data):
            break
        out.append(np.frombuffer(data, dtype=np.int64, count=k, offset=i + 4))
        i += 4 + 8 * k
    return out


before = len(records())
rng = random.Random(77)
body = {"input_ids": [rng.randrange(1000, 150000) for _ in range(2000)],
        "sampling_params": {"max_new_tokens": 96, "temperature": 0, "ignore_eos": True}}
req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=900) as r:
    out = json.loads(r.read())
time.sleep(1)
rows = [x for s in records()[before:] for x in s.reshape(-1, 8)]
fixed = sum(1 for x in rows if (x[1:] == 100).all())
print(f"/generate probe: reply {out.get('output_ids', [])[:8]}...; {len(rows)} verify rows, proposals all 100 in {fixed}")
