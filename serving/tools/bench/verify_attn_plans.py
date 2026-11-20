"""Time launch plans of the fused verify attention op on sliding layers (rig-only).

    cd /tmp && PYTHONPATH=/work/serving/wt-next/python python /work/serving/rig/bench/verify_attn_plans.py [--batches 1,2,3,4,5]
For each batch size: the batch-1 kernel (lean8s, clusters of 16) against attn8 with clusters of 12 / 6, as CUDA-graph
replays of 62 calls (one decode step's worth of layers) on rotating K / V caches so L2 is cold between calls;
median of --reps replays, microseconds per call. Also checks that both plans write byte-identical cache rows and
reports the relative L2 difference of their outputs.
"""

import argparse
import statistics
import sys
import time

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

HQ, HKV, D, L = 16, 2, 64, 8
WIDTH = 131072
EPS = 1e-5
SCALING = D**-0.5 * 5.4730064863875
ROWS = 1 << 19
NCACHE = 8
CALLS = 62


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="1,2,3,4,5")
    ap.add_argument("--reps", type=int, default=30)
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.kernels.ops.attention import muse_spark_verify_attention as VA
    from sglang.srt.layers.rotary_embedding import get_rope

    dev = torch.device("cuda", 0)
    e4 = torch.float8_e4m3fn
    g = torch.Generator(device=dev).manual_seed(0)
    cos_sin = get_rope(D, rotary_dim=D, max_position=WIDTH, base=10000.0, is_neox_style=False,
                       dtype=torch.float32).cos_sin_cache.to(dev).contiguous()
    caches = [(torch.randn(ROWS, HKV * D, generator=g, device=dev).to(torch.bfloat16).to(e4),
               torch.randn(ROWS, HKV * D, generator=g, device=dev).to(torch.bfloat16).to(e4)) for _ in range(NCACHE)]

    def inputs(batch):
        lens = torch.randint(20000, 120000, (batch,), generator=g, device=dev)
        table = torch.randint(1, ROWS - 4096, (batch, WIDTH), generator=g, device=dev, dtype=torch.int32)
        loc = torch.zeros(batch * L, dtype=torch.int64, device=dev)
        for b in range(batch):
            new = ROWS - 4096 + b * L + torch.arange(L, device=dev)
            loc[b * L : (b + 1) * L] = new
            table[b, int(lens[b]) : int(lens[b]) + L] = new.to(torch.int32)
        positions = (lens[:, None] + torch.arange(L, device=dev)[None, :]).reshape(-1).to(torch.int64)
        qkv = (torch.randn(batch * L, (2 * HQ + 2 * HKV) * D, generator=g, device=dev) * 1.5).to(torch.bfloat16)
        return qkv, positions, (lens + L).to(torch.int32), table, loc

    def call(inp, kc, vc, plan):
        qkv, positions, seqlens, table, loc = inp
        return VA.muse_spark_verify_attention(
            qkv=qkv, positions=positions, cos_sin_cache=cos_sin, cache_seqlens=seqlens, page_table=table,
            cache_loc=loc, k_cache=kc, v_cache=vc, plan=plan, window=2048, qk_scale=SCALING, eps=EPS)

    with torch.inference_mode():
        for batch in [int(x) for x in args.batches.split(",")]:
            lanes = VA.verify_attention_plan(batch, 2048, HKV, WIDTH, dev).norm_lanes
            plans = {"lean8s 1x16": VA.VerifyAttentionPlan(kernel=2, num_clusters=1, cluster_size=16, norm_lanes=lanes),
                     "attn8 1x12": VA.VerifyAttentionPlan(kernel=0, num_clusters=1, cluster_size=12, norm_lanes=lanes),
                     "attn8 1x6": VA.VerifyAttentionPlan(kernel=0, num_clusters=1, cluster_size=6, norm_lanes=lanes)}
            inp = inputs(batch)
            cells, outs, rows = [], {}, {}
            for name, plan in plans.items():
                kc, vc = caches[0][0].clone(), caches[0][1].clone()
                outs[name] = call(inp, kc, vc, plan)
                rows[name] = (kc[inp[4]].view(torch.uint8).clone(), vc[inp[4]].view(torch.uint8).clone())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for i in range(CALLS):
                        call(inp, *caches[i % NCACHE], plan)
                times = []
                for _ in range(args.reps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    graph.replay()
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) / CALLS * 1e6)
                cells.append(f"{name} {statistics.median(times):6.2f}")
                del graph
            ref = "attn8 1x12"
            same = all(torch.equal(rows[n][0], rows[ref][0]) and torch.equal(rows[n][1], rows[ref][1]) for n in plans)
            rel = float((outs["lean8s 1x16"].float() - outs[ref].float()).norm() / outs[ref].float().norm())
            print(f"B{batch} sliding us per call: " + " | ".join(cells) + f" | cache rows identical {same} | lean vs attn8 rel {rel:.2e}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
