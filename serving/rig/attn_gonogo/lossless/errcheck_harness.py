# The harness's own check (reference.check_implementation) on harness inputs (ctx 80,000, scored dists: soft on
# sliding, coherent on full), layouts a (scattered rows) and b (contiguous), for the stock chain and lossless Tier A.
# Usage: python errcheck_harness.py --batches 1,2,4,8,16,32 --tag harness_check
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import gen  # noqa: E402
import reference as R  # noqa: E402
import tierA_lossless as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--batches", default="1,2,4,8,16,32")
ap.add_argument("--tag", default="harness_check")
args = ap.parse_args()
impls, _ = gen.load_impls(["baseline"])
impls["lossless"] = T.kernel_fn
res = []
for layout in ("a", "b"):
    for b in [int(v) for v in args.batches.split(",")]:
        for layer in ("sliding", "full"):
            data = gen.generate(**gen.case(b, layer), layout=layout)
            loc = data["cache_loc"]
            kf = data["k_cache"].view(torch.uint8).view(-1, 128)
            vf = data["v_cache"].view(torch.uint8).view(-1, 128)
            k0, v0 = kf[loc].clone(), vf[loc].clone()
            line = f"{layout} B{b:<2d} {layer:7s}"
            rows = {}
            for n, fn in impls.items():
                kf[loc], vf[loc] = k0, v0
                out = fn(data)
                torch.cuda.synchronize()
                raw = R.collect(data, out)
                ok, msg = R.check_implementation(data, raw)
                rows[n] = raw
                res.append(dict(layout=layout, batch=b, layer=layer, impl=n, ok=ok, msg=msg))
                line += f" | {n} {'ok' if ok else 'FAIL'} {msg.split('[')[0].strip()}"
            same_kv = bool(torch.equal(rows["baseline"][out.numel() * 2:], rows["lossless"][out.numel() * 2:]))
            res[-1]["kv_rows_identical_to_stock"] = same_kv
            print(line + f" | new K/V rows identical to stock: {same_kv}", flush=True)
            json.dump(res, open(os.path.join(HERE, f"{args.tag}.json"), "w"), indent=1)
            del data
            torch.cuda.empty_cache()
