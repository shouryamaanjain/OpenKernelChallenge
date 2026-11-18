#!/usr/bin/env python3
"""Runs a lane of harness configurations, one JSON summary per configuration."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import harness

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
S = harness.SIZES_TABLE


def base(**kw):
    kw.setdefault("passes", 100000)
    c = dict(world=4, layers=8, passes=100, seed=1, sizes=S["mix"], order="random", gpu_scale=0.5, host_scale=0.5,
             slow_rank=-1, p_sync=0.05, p_barrier=0.3, p_logits=0.6, fault=None, peer_timeout=None, mutate="",
             layers_var=None, max_s=1500)
    c.update(kw)
    return c


LANES = {
    "w4": [
        ("w4-mix-L6to12", base(world=4, layers_var=[6, 7, 8, 9, 10, 11, 12], max_s=900, seed=11)),
        ("w4-onethree-cycle", base(world=4, layers=8, sizes=S["one-three"], order="cycle", max_s=400, seed=12)),
        ("w4-backtoback-sync", base(world=4, layers_var=[6, 12], max_s=400, seed=13, p_sync=0.3, p_barrier=0.0, p_logits=0.0)),
        ("w4-slow0", base(world=4, layers=6, max_s=300, seed=14, slow_rank=0)),
        ("w4-short-parts-L0-1", base(world=4, layers_var=[0, 1], sizes=S["three"], max_s=200, seed=15)),
        ("w4-hostheavy", base(world=4, layers_var=[6, 9, 12], max_s=400, seed=16, gpu_scale=0.1, host_scale=2.0)),
        ("w4-overlap-onethree", base(world=4, layers=8, sizes=S["one-three"], order="cycle", max_s=400, seed=32, overlap=True)),
        ("w4-gpuheavy", base(world=4, layers_var=[6, 9, 12], max_s=400, seed=17, gpu_scale=3.0, host_scale=0.1)),
    ],
    "w8": [
        ("w8-mix-L6to12", base(world=8, layers_var=[6, 7, 8, 9, 10, 11, 12], max_s=900, seed=21)),
        ("w8-onethree-cycle", base(world=8, layers=8, sizes=S["one-three"], order="cycle", max_s=500, seed=22)),
        ("w8-slow3", base(world=8, layers=6, sizes=S["three"], max_s=400, seed=23, slow_rank=3)),
        ("w8-backtoback-sync", base(world=8, layers_var=[6, 12], max_s=500, seed=24, p_sync=0.3, p_barrier=0.0, p_logits=0.0)),
        ("w8-short-parts-L0-1", base(world=8, layers_var=[0, 1], sizes=S["three"], max_s=300, seed=25)),
        ("w8-overlap-mix", base(world=8, layers_var=[6, 8, 10, 12], max_s=500, seed=31, overlap=True)),
        ("w8-L62", base(world=8, layers=62, sizes=S["three"], max_s=400, seed=26)),
    ],
    "faults": [],
    "extra": [
        ("w8-host-stalls", base(world=8, layers=6, sizes=S["three"], max_s=600, seed=51, gpu_scale=0.2, host_scale=10.0)),
        ("w8-gpu-skew", base(world=8, layers_var=[6, 9], sizes=S["mix"], max_s=600, seed=52, gpu_scale=5.0, host_scale=0.2)),
        ("w4-sync-every-gather", base(world=4, layers_var=[6, 12], sizes=S["three"], max_s=400, seed=53, p_sync=1.0)),
    ],
}


def fault(name, world, **f):
    return (name, base(world=world, layers=4, sizes=S["three"], order="cycle", passes=6, seed=41, p_barrier=0.0,
                       p_logits=0.0, peer_timeout=10.0, fault=f, max_s=200))


LANES["late"] = [
    ("w8-three-L6to12", base(world=8, layers_var=[6, 8, 10, 12], sizes=S["three"], max_s=900, seed=61)),
    ("w8-rare-big-stalls", base(world=8, layers=6, sizes=S["mix"], max_s=600, seed=62, stall_p=0.001)),
]

LANES["faults"] = [
    fault("F1-w8-r5-p0-L1-start", 8, kind="raise", rank=5, part=0, layer=1, where="start", **{"pass": 3}),
    fault("F2-w8-r2-p2-L0-start", 8, kind="raise", rank=2, part=2, layer=0, where="start", **{"pass": 3}),
    fault("F3-w8-r7-p1-L3-mid", 8, kind="raise", rank=7, part=1, layer=3, where="mid", **{"pass": 3}),
    fault("F4-w8-r0-p2-L3-mid", 8, kind="raise", rank=0, part=2, layer=3, where="mid", **{"pass": 3}),
    fault("F5-w8-allranks-p1-L2-start", 8, kind="raise", rank=-1, part=1, layer=2, where="start", **{"pass": 3}),
    fault("F6-w8-r3-thread-start", 8, kind="thread_start", rank=3, **{"pass": 3}),
    fault("F8-w8-r4-nosplit", 8, kind="nosplit", rank=4, **{"pass": 3}),
    fault("F7-w4-r1-p0-L1-start", 4, kind="raise", rank=1, part=0, layer=1, where="start", **{"pass": 3}),
]

if __name__ == "__main__":
    lane = sys.argv[1]
    only = sys.argv[2:] or None
    for name, cfg in LANES[lane]:
        if only and name not in only:
            continue
        t = time.time()
        out = harness.run_config(cfg, hang_s=20.0)
        s = harness.summarize(out)
        s["name"] = name
        with open(os.path.join(OUT, name + ".json"), "w") as f:
            json.dump(dict(summary=s, cfg=cfg, dumps=out["dumps"] if out["hung"] else {},
                           results=out["results"]), f, default=str)
        print(time.strftime("%H:%M:%S"), name, json.dumps({k: s[k] for k in ("hung", "time_boxed", "passes", "parts_hist", "n_errors", "exceptions", "elapsed", "keep_order", "loans")}, default=str), flush=True)
