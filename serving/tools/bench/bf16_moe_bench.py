"""Time the Muse Spark BF16 experts (layers 0 and 61) at one TP8/EP8 rank's shapes.

Run inside the okc-serve container:
    python /work/serving/rig/bench/bf16_moe_bench.py [--tokens 8,32,128,256] [--skew 0]
Builds MuseSpark1xBf16Experts with random weights, lets it pick its runner the way the model
does (`prepare_trtllm_weights`; Triton fused MoE on Hopper), and times CUDA-graph replays of
`forward` with a cold L2 before every replay.
"""

import argparse
import sys

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="8,32,128,256")
    ap.add_argument("--skew", type=float, default=0.0)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--local-experts", type=int, default=32)
    ap.add_argument("--device-name", default="NVIDIA H200",
                    help="device name used to look up the tuned Triton MoE config")
    ap.add_argument("--block-m", type=int, default=0, help="override BLOCK_SIZE_M of both GEMMs")
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    import sglang
    from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe_triton_config as C
    from sglang.srt.runtime_context import get_context

    print("sglang from", sglang.__file__)
    C.get_device_name = lambda *a, **k: args.device_name
    if args.block_m:
        orig = C.get_moe_configs.__wrapped__

        def patched(*a, **k):
            cfgs = orig(*a, **k)
            return None if cfgs is None else {
                m: {**c, "BLOCK_SIZE_M": args.block_m} for m, c in cfgs.items()
            }

        C.get_moe_configs = patched
    ctx = get_context().override_server_args(
        model_path="dummy", device="cuda", moe_runner_backend="auto",
        ep_dispatch_algorithm=None, enable_eplb=False, enable_waterfill=False,
    )
    ctx.__enter__()
    torch.manual_seed(0)
    dtype = torch.bfloat16
    L, G, H = args.local_experts, 256, 4096
    layer = MuseSpark1xBf16Experts(
        num_experts=G, num_local_experts=L, local_expert_offset=0,
        expert_hidden_size=H, intermediate_size=H, top_k=8,
    ).to("cuda", dtype)
    with torch.no_grad():
        for p in (layer.gate_up_proj, layer.down_proj):
            for e in range(L):
                p.data[e].normal_(0, 0.02)
    post = MuseSpark1xRMSNormWithInputScale(H, eps=1e-8).to("cuda", dtype)
    post.weight.data.copy_(torch.linspace(0.5, 1.5, H, device="cuda", dtype=dtype))
    layer.post_expert_norm = post
    layer.prepare_trtllm_weights(post)
    print(f"runner: trtllm={layer.use_trtllm} triton={layer.use_triton}")
    gen = torch.Generator().manual_seed(0)
    with B.gpu_lock(), torch.inference_mode():
        fixed = B.fixed_cost(args.reps)
        for tokens in [int(t) for t in args.tokens.split(",")]:
            x = torch.randn((tokens, H), device="cuda", dtype=dtype) / 20
            ids = B.make_routes(tokens, 8, G, args.skew, gen)
            weights = torch.rand((tokens, 8), device="cuda") + 0.1
            local = ids[ids < L]
            distinct = int(torch.unique(local).numel())

            def full():
                return layer(x, weights, ids, post)

            g, out = B.capture(full)
            t = B.time_graphs([g], args.reps, fixed)[0]
            mb = distinct * (2 * H * H + H * H) * 2 / 1e6
            print(
                f"T={tokens:4d} local_routes={int(local.numel()):4d} distinct={distinct:2d} "
                f"weights_touched={mb:6.0f} MB | forward {t:8.1f} us | "
                f"finite={bool(torch.isfinite(out).all())}"
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
