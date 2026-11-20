"""Time the four dense BF16 projections of one Muse Spark layer at one TP8 rank's shapes.

Run inside the okc-serve container:
    python /work/serving/rig/bench/dense_bench.py [--tokens 8,32,128,256]
Uses the server's own dispatch (`bf16_gemm_dispatch`, which is cuBLAS on Hopper for more than
one token) under a CUDA graph with a cold L2 before every replay, and prints the time next to
the time needed just to stream the weight once at the measured copy bandwidth.
"""

import argparse
import sys

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

# name, in_features, out_features (per TP8 rank)
SHAPES = [
    ("qkv_gate", 8192, 2304),
    ("o_proj", 1024, 8192),
    ("pre_expert", 8192, 4096),
    ("post_expert", 4096, 8192),
]


def stream_bandwidth(reps=20):
    """Bytes/us for a large read (sum over a 1 GB BF16 tensor), as a floor reference."""
    buf = torch.ones(512 << 20, dtype=torch.bfloat16, device="cuda")
    ts = []
    for _ in range(reps):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        buf.view(torch.int16).sum()
        b.record()
        ts.append((a, b))
    torch.cuda.synchronize()
    us = sorted(a.elapsed_time(b) * 1e3 for a, b in ts)[len(ts) // 2]
    return buf.numel() * 2 / us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="8,32,128,256")
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    torch.manual_seed(0)
    with B.gpu_lock(), torch.inference_mode():
        bw = stream_bandwidth()
        fixed = B.fixed_cost(args.reps)
        print(f"read bandwidth {bw / 1e6:.2f} TB/s | graph fixed cost {fixed:.1f} us")
        weights = {
            n: torch.randn((o, i), device="cuda", dtype=torch.bfloat16) / 64
            for n, i, o in SHAPES
        }
        for tokens in [int(t) for t in args.tokens.split(",")]:
            graphs, names, keep = [], [], []
            for n, i, o in SHAPES:
                x = torch.randn((tokens, i), device="cuda", dtype=torch.bfloat16)
                w = weights[n]

                def f(x=x, w=w):
                    return bf16_gemm_dispatch(x, w, None)

                g, out = B.capture(f)
                graphs.append(g)
                names.append(n)
                keep.append((f, out))
            t = B.time_graphs(graphs, args.reps, fixed)
            cells = "  ".join(
                f"{n} {v:6.1f} (floor {weights[n].numel() * 2 / bw:5.1f})"
                for n, v in zip(names, t)
            )
            floor = sum(w.numel() * 2 / bw for w in weights.values())
            print(f"T={tokens:4d} | {cells} | sum {sum(t):6.1f} (floor {floor:5.1f})")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
