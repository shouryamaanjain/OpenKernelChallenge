# Output error vs the harness reference, per impl, on the same inputs (the block's cache rows are restored before
# each impl). Columns: the harness check (pass/fail, relative L2 vs the FP32 reference with bf16 queries attending the
# impl's own new cache entries, its bound), max |out - ref|, and the reference's own error with FP8 E4M3 queries.
# Usage: python err.py --shapes all|1s,16f --layouts a --impls baseline,final,tierA,tierA_a8 --tag NAME
import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen  # noqa: E402
import reference as R  # noqa: E402
from checks import relative_l2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="all")
ap.add_argument("--layouts", default="a")
ap.add_argument("--impls", default="baseline,final,tierA,tierA_a8")
ap.add_argument("--tag", default="err")
args = ap.parse_args()
names = args.impls.split(",")
impls, mods = gen.load_impls(names)
results = []
out_path = os.path.join(HERE, "raw", f"{args.tag}.json")
for layout in args.layouts.split(","):
    for batch, layer in gen.parse_shapes(args.shapes):
        c = gen.case(batch, layer)
        data = gen.generate(**c, layout=layout)
        loc = data["cache_loc"]
        hkv = data["config"]["num_kv_heads"]
        kf = data["k_cache"].view(torch.uint8).view(-1, hkv * 64)
        vf = data["v_cache"].view(torch.uint8).view(-1, hkv * 64)
        k0, v0 = kf[loc].clone(), vf[loc].clone()
        for n in names:
            if n == "tierA_a8" and not (batch == 1 and layer == "sliding"):
                continue
            kf[loc], vf[loc] = k0, v0
            out = impls[n](data)
            torch.cuda.synchronize()
            ok, msg = R.check_implementation(data, R.collect(data, out))
            _, k, v = R.unpack(R.collect(data, out), data["config"])
            ref = R.ref_kernel(data, new_kv=(k, v))[0].to(torch.bfloat16)
            ref8 = R.ref_kernel(data, torch.float8_e4m3fn, new_kv=(k, v))[0].to(torch.bfloat16)
            rel = relative_l2(out, ref)
            mx = float((out.float() - ref.float()).abs().max())
            rel8, mx8 = relative_l2(ref8, ref), float((ref8.float() - ref.float()).abs().max())
            row = dict(layout=layout, batch=batch, layer=layer, impl=n, ok=ok, rel_l2=rel, max_abs=mx,
                       ref_e4m3_rel_l2=rel8, ref_e4m3_max_abs=mx8, ref_absmax=float(ref.float().abs().max()), msg=msg)
            results.append(row)
            print(f"{layout} B{batch:<2d} {layer:7s} {n:9s} {'ok  ' if ok else 'FAIL'} rel {rel:.4e} maxabs {mx:.4e} | "
                  f"ref-e4m3q rel {rel8:.4e} maxabs {mx8:.4e} | {msg}", flush=True)
            json.dump(results, open(out_path, "w"), indent=1)
        del data
        torch.cuda.empty_cache()
print("wrote", out_path)
