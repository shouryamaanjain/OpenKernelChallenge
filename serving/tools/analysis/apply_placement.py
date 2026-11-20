"""Renumber recorded routing by a static expert placement: logical expert ids -> physical ids.

    python apply_placement.py routes.npy placement.json out.npy [--max-rows N]
placement.json is the --init-expert-location file ({"physical_to_logical_map": [layers][experts]}).
The output has the same shape; benches that take EP rank r = physical ids [32r, 32r+32) then see the
load each rank would get under that placement.
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("routes")
ap.add_argument("placement")
ap.add_argument("out")
ap.add_argument("--max-rows", type=int, default=0)
args = ap.parse_args()
routes = np.load(args.routes, mmap_mode="r")
if args.max_rows:
    routes = routes[: args.max_rows]
p2l = np.asarray(json.load(open(args.placement))["physical_to_logical_map"])
l2p = np.empty_like(p2l)
for li in range(p2l.shape[0]):
    l2p[li, p2l[li]] = np.arange(p2l.shape[1])
out = np.empty(routes.shape, dtype=np.int16)
for li in range(routes.shape[1]):
    out[:, li, :] = l2p[li][np.asarray(routes[:, li, :]).astype(np.int64)]
np.save(args.out, out)
print(out.shape, "written to", args.out)
