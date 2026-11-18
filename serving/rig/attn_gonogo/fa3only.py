# FA3 alone (flash_attn_with_kvcache, exactly the baseline's call, FP8 Q) timed like bench.py, to compare the
# kernel-track image's sgl_kernel (0.4.9) with the serving image's (0.4.10) on identical inputs.
# Usage (either container): python fa3only.py --shapes all --layouts a,b --tag fa3_<image>
import argparse
import json
import os
import statistics
import sys

import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="all")
ap.add_argument("--layouts", default="a,b")
ap.add_argument("--reps", type=int, default=100)
ap.add_argument("--tag", default="fa3")
args = ap.parse_args()
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")


def graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


x = torch.zeros(1, device="cuda")
g_empty = graph(lambda: x.add_(1))
res = []
for layout in args.layouts.split(","):
    for batch, layer in gen.parse_shapes(args.shapes):
        d = gen.generate(**gen.case(batch, layer), layout=layout)
        cfg = d["config"]
        q = torch.randn((batch * 8, 16, 64), device="cuda").to(torch.float8_e4m3fn)
        w = cfg["window"]

        def fa(d=d, q=q, w=w):
            return flash_attn_with_kvcache(q=q, k_cache=d["k_cache"], v_cache=d["v_cache"], page_table=d["page_table"],
                                           cache_seqlens=d["cache_seqlens"], cu_seqlens_q=d["cu_seqlens_q"],
                                           max_seqlen_q=8, softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
                                           causal=True, window_size=(w - 1, 0) if w else (-1, -1),
                                           scheduler_metadata=None)
        g = graph(fa)
        ts, te = [], []
        for rep in range(args.reps):
            for gg, lst in ((g, ts), (g_empty, te)):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                gg.replay()
                b.record()
                torch.cuda.synchronize()
                lst.append(a.elapsed_time(b) * 1e3)
        t = statistics.median(ts) - statistics.median(te)
        res.append(dict(layout=layout, batch=batch, layer=layer, fa3_us=t))
        print(f"{layout} B{batch:<2d} {layer:7s} fa3 {t:7.2f} us", flush=True)
        del g, d
        torch.cuda.empty_cache()
json.dump(res, open(os.path.join(HERE, "raw", f"{args.tag}.json"), "w"), indent=1)
