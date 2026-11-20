"""Bound probe: one rank's BF16 experts (layers 0 and 61) over a prefill part as per-expert cuBLAS GEMMs on rows
sorted by expert (the arithmetic of stock's reference loop in MuseSpark1xBf16Experts.forward, with the fused
finalize's fp32 norm and accumulation), against stock's Triton fused experts.

Run inside the okc-serve container, GPU otherwise idle:
    python /work/serving/rig/bench/bf16_loop_bench.py [--rows 16384,10928,6000,1024] [--skew 0]
Per row count: time and peak allocation of both, and how far the outputs are apart (same precision, another
summation order: expected equal except for single bf16 roundings).
"""
import argparse
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="16384,10928,6000,1024")
    ap.add_argument("--skew", type=float, default=0.0)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--device-name", default="NVIDIA H200")
    ap.add_argument("--routes", default="", help=".npy of recorded global top-k ids, [rows, 8] or [layers, rows, 8]")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--rank", type=int, default=-1, help="the EP rank whose experts are local; -1 = the busiest")
    ap.add_argument("--block", type=int, default=8192, help="lean3: routes per GEMM block (its finalize takes half as many rows)")
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe_triton_config as C
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
    from sglang.srt.runtime_context import get_context

    C.get_device_name = lambda *a, **k: args.device_name
    ctx = get_context().override_server_args(
        model_path="dummy", device="cuda", moe_runner_backend="auto",
        ep_dispatch_algorithm=None, enable_eplb=False, enable_waterfill=False,
    )
    ctx.__enter__()
    torch.manual_seed(0)
    dtype = torch.bfloat16
    L, G, H, K = 32, 256, 4096, 8
    layer = MuseSpark1xBf16Experts(
        num_experts=G, num_local_experts=L, local_expert_offset=0,
        expert_hidden_size=H, intermediate_size=H, top_k=K,
    ).to("cuda", dtype)
    with torch.no_grad():
        for p in (layer.gate_up_proj, layer.down_proj):
            for e in range(L):
                p.data[e].normal_(0, 0.02)
    post = MuseSpark1xRMSNormWithInputScale(H, eps=1e-8).to("cuda", dtype)
    post.weight.data.copy_(torch.linspace(0.5, 1.5, H, device="cuda", dtype=dtype))
    layer.post_expert_norm = post
    layer.prepare_trtllm_weights(post)
    weight, eps, weight_first = layer._finalize_norm_params(post)
    print(f"runner: trtllm={layer.use_trtllm} triton={layer.use_triton}; norm weight_first={weight_first} eps={eps}")
    gen = torch.Generator().manual_seed(0)

    def run(fn):
        fn()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(args.reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        return out, sorted(times)[len(times) // 2] * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30

    with B.gpu_lock(), torch.inference_mode():
        for rows in [int(t) for t in args.rows.split(",")]:
            x = torch.randn((rows, H), device="cuda", dtype=dtype) / 20
            ids = B.make_routes(rows, K, G, args.skew, gen)
            if args.routes:
                # Recorded routing of one layer: [rows, top-k] global ids; this rank's experts are the first L.
                import numpy as np

                rec = np.load(args.routes, mmap_mode="r")
                rec = np.asarray(rec[:rows, args.layer] if rec.ndim == 3 else rec[:rows]).astype("int32")
                if args.rank < 0:  # the rank with the most routes
                    args.rank = int(np.bincount(rec.reshape(-1) // L, minlength=G // L).argmax())
                ids = torch.from_numpy((rec - L * args.rank) % G).to("cuda")
                rows = ids.shape[0]
                x = x[:rows]
            scores = torch.rand((rows, K), device="cuda") + 0.1
            # What the host would know from the lending path's count readback: routes per local expert.
            counts = torch.bincount(ids.reshape(-1)[ids.reshape(-1) < L].long(), minlength=L).tolist()
            w32 = weight.float()

            def stock():
                return layer(x, scores, ids, post)

            def loop():
                flat = ids.reshape(-1).long()
                # Local routes in expert order, rows ascending within an expert (stable sort; no host sync).
                key = torch.where(flat < L, flat, L)
                order = torch.sort(key, stable=True).indices
                out = torch.zeros((rows, H), dtype=torch.float32, device=x.device)
                start = 0
                for e, n in enumerate(counts):
                    if n == 0:
                        continue
                    route = order[start : start + n]
                    row, slot = route // K, route % K
                    gate, up = F.linear(x.index_select(0, row), layer.gate_up_proj[e]).chunk(2, dim=-1)
                    f = F.linear(F.silu(gate) * up, layer.down_proj[e]).float()
                    if weight_first:
                        f = f * w32
                        f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
                    else:
                        f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps) * w32
                    out.index_add_(0, row, f * scores[row, slot].unsqueeze(-1))
                    start += n
                return out.to(dtype)

            def lean():
                # Two cuBLAS GEMMs per expert into stock's [rows, top-k, hidden] layout, then stock's own finalize.
                from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
                    fused_post_expert_norm_weighted_sum,
                )

                flat = ids.reshape(-1).long()
                order = torch.sort(torch.where(flat < L, flat, L), stable=True).indices
                expert_output = x.new_zeros((rows, K, H))
                slots = expert_output.view(rows * K, H)
                start = 0
                for e, n in enumerate(counts):
                    if n == 0:
                        continue
                    route = order[start : start + n]
                    gate, up = F.linear(x.index_select(0, route // K), layer.gate_up_proj[e]).chunk(2, dim=-1)
                    slots.index_copy_(0, route, F.linear(F.silu(gate) * up, layer.down_proj[e]))
                    start += n
                return fused_post_expert_norm_weighted_sum(
                    expert_output, scores, norm_weight=weight, eps=eps, weight_first=weight_first, apply_norm=True
                ).to(dtype)

            def lean2():
                # One gather, the two GEMMs per expert written into shared buffers, one activation, one scatter into
                # stock's [rows, top-k, hidden] layout, stock's finalize.
                from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
                    fused_post_expert_norm_weighted_sum,
                )

                flat = ids.reshape(-1).long()
                total = sum(counts)
                order = torch.sort(torch.where(flat < L, flat, L), stable=True).indices[:total]
                gathered = x.index_select(0, order // K)
                gate_up = x.new_empty((total, 2 * H))
                start = 0
                for e, n in enumerate(counts):
                    if n:
                        torch.mm(gathered[start : start + n], layer.gate_up_proj[e].t(), out=gate_up[start : start + n])
                        start += n
                act = F.silu(gate_up[:, :H]) * gate_up[:, H:]
                down = x.new_empty((total, H))
                start = 0
                for e, n in enumerate(counts):
                    if n:
                        torch.mm(act[start : start + n], layer.down_proj[e].t(), out=down[start : start + n])
                        start += n
                expert_output = x.new_zeros((rows, K, H))
                expert_output.view(rows * K, H).index_copy_(0, order, down)
                return fused_post_expert_norm_weighted_sum(
                    expert_output, scores, norm_weight=weight, eps=eps, weight_first=weight_first, apply_norm=True
                ).to(dtype)

            def lean3(block=args.block):
                # lean2 with bounded scratch: GEMM blocks of `block` routes (cut inside an expert where needed) into
                # one-size buffers, and stock's finalize over block // 2 rows at a time (other rows' routes go to a
                # spare last row of the dense buffer). No host sync beyond the route counts.
                from sglang.kernels.ops.activation.activation import silu_and_mul
                from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
                    fused_post_expert_norm_weighted_sum,
                )

                ends = [0]
                for n in counts:
                    ends.append(ends[-1] + n)
                total = ends[-1]
                flat = ids.reshape(-1).long()
                order = torch.sort(torch.where(flat < L, flat, L), stable=True).indices[:total]
                selected, gate_up, hidden = (x.new_empty((block, width)) for width in (H, 2 * H, H))
                down = x.new_empty((max(total, 2 * rows), H))
                for start in range(0, total, block):
                    size = min(block, total - start)
                    torch.index_select(x, 0, order[start : start + size] // K, out=selected[:size])
                    for source, weights, out in ((selected, layer.gate_up_proj, gate_up), (hidden, layer.down_proj, down[start:])):
                        for e in range(L):
                            a_, b_ = max(ends[e] - start, 0), min(ends[e + 1] - start, size)
                            if a_ < b_:
                                torch.mm(source[a_:b_], weights[e].t(), out=out[a_:b_])
                        if out is gate_up:
                            silu_and_mul(gate_up[:size], hidden[:size])
                step = block // 2
                outputs = down.new_empty((step * K + 1, H))
                down = down[:total]
                parts = []
                for start in range(0, rows, step):
                    size = min(step, rows - start) * K
                    spot = order - start * K
                    outputs.zero_()
                    outputs.index_copy_(0, torch.where((spot >= 0) & (spot < size), spot, step * K), down)
                    parts.append(fused_post_expert_norm_weighted_sum(
                        outputs[:size].view(-1, K, H), scores[start : start + step], norm_weight=weight, eps=eps,
                        weight_first=weight_first, apply_norm=True))
                return torch.cat(parts).to(dtype)

            def lean4(block=args.block, step=0):
                # lean3's GEMM blocks; the dense [rows, top-k, hidden] input of stock's finalize is GATHERED a slice of
                # rows at a time (each dense slot reads its route's output, or a zero row): no scan of all routes
                # per slice.
                from sglang.kernels.ops.activation.activation import silu_and_mul
                from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
                    fused_post_expert_norm_weighted_sum,
                )

                ends = [0]
                for n in counts:
                    ends.append(ends[-1] + n)
                total = ends[-1]
                flat = ids.reshape(-1).long()
                order = torch.sort(torch.where(flat < L, flat, L), stable=True).indices[:total]
                selected, gate_up, hidden = (x.new_empty((block, width)) for width in (H, 2 * H, H))
                down = x.new_empty((max(total, 2 * rows) + 1, H))
                for start in range(0, total, block):
                    size = min(block, total - start)
                    torch.index_select(x, 0, order[start : start + size] // K, out=selected[:size])
                    for source, weights, out in ((selected, layer.gate_up_proj, gate_up), (hidden, layer.down_proj, down[start:])):
                        for e in range(L):
                            a_, b_ = max(ends[e] - start, 0), min(ends[e + 1] - start, size)
                            if a_ < b_:
                                torch.mm(source[a_:b_], weights[e].t(), out=out[a_:b_])
                        if out is gate_up:
                            silu_and_mul(gate_up[:size], hidden[:size])
                # Dense slot -> its route's row of `down`; slots of other ranks' experts -> the zero row.
                down[total] = 0
                slot = order.new_full((rows * K,), total)
                slot[order] = torch.arange(total, device=order.device)
                # (even slices of at most half a block of rows, as in the tree: no short last slice)
                step = step or -(-rows // -(-rows // (block // 2)))
                parts = [
                    fused_post_expert_norm_weighted_sum(
                        down.index_select(0, slot[start * K : (start + step) * K]).view(-1, K, H), scores[start : start + step],
                        norm_weight=weight, eps=eps, weight_first=weight_first, apply_norm=True)
                    for start in range(0, rows, step)
                ]
                return torch.cat(parts).to(dtype)

            def gemms_only():
                # The GPU floor of the two GEMMs alone (no gather, no scatter, no finalize).
                start = 0
                for e, n in enumerate(counts):
                    if n == 0:
                        continue
                    gate, up = F.linear(x[start : start + n], layer.gate_up_proj[e]).chunk(2, dim=-1)
                    F.linear(gate * up, layer.down_proj[e])
                    start += n
                return x

            a, ta, pa = run(stock)
            b, tb, pb = run(loop)
            c, tc, pc = run(lean)
            _, tg, _ = run(gemms_only)
            d, td, pd = run(lean2)
            # PyTorch lets cuBLAS reduce BF16 GEMMs with BF16 partial sums by default (FAST_16BF); the fused
            # kernel accumulates in fp32. The same form with the reduction held at fp32:
            flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            try:
                e2, te, pe = run(lean2)
                e3, t3, p3 = run(lean3)
                e4, t4, p4 = run(lambda: lean3(args.block // 2))
                more = [(f"lean4 block {args.block} step {st_}", *run(lambda: lean4(args.block, st_))) for st_ in (0, args.block // 2, args.block // 4, args.block)]
                more.append((f"lean4 block {args.block // 2} step {args.block // 2}", *run(lambda: lean4(args.block // 2, args.block // 2))))
                more.append((f"lean4 block {2 * args.block} step {args.block // 2}", *run(lambda: lean4(2 * args.block, args.block // 2))))
            finally:
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flag
            for name, e_, t_, p_ in ((f"lean3 block {args.block}", e3, t3, p3), (f"lean3 block {args.block // 2}", e4, t4, p4), *more):
                print(f"rows={rows:6d} {name} (fp32 reductions): {t_:6.2f} ms peak {p_:5.2f} GiB ({p_ * 2**20 / rows:.0f} KiB per row) | time x{t_ / ta:.3f} of "
                      f"Triton, x{t_ / te:.3f} of lean2 | equal to lean2 {(e2 == e_).float().mean().item():.4f} | elements equal to Triton "
                      f"{(a == e_).float().mean().item():.4f}, max |diff| {(a.float() - e_.float()).abs().max().item():.3e}")
            print(f"rows={rows:6d} lean2 with fp32 reductions (default flag was {flag}): {te:6.2f} ms peak {pe:5.2f} GiB | time x{te / ta:.3f} of Triton | "
                  f"equal to default-flag lean2 {(d == e2).float().mean().item():.4f} | elements equal to Triton {(a == e2).float().mean().item():.4f}, "
                  f"max |diff| {(a.float() - e2.float()).abs().max().item():.3e}")
            print(f"rows={rows:6d} lean2: {td:6.2f} ms peak {pd:5.2f} GiB | time x{td / ta:.3f} of Triton | equal to lean {bool(torch.equal(c, d))}, "
                  f"elements equal to Triton {(a == d).float().mean().item():.4f}")
            same_c = (a == c).float().mean().item()
            print(f"rows={rows:6d} lean: {tc:6.2f} ms peak {pc:5.2f} GiB | time x{tc / ta:.3f} of Triton | elements equal {same_c:.4f}, "
                  f"max |diff| {(a.float() - c.float()).abs().max().item():.3e} | the two GEMMs alone {tg:6.2f} ms")
            diff = (a.float() - b.float()).abs()
            scale = a.float().abs().mean().item()
            same = (a == b).float().mean().item()
            print(f"rows={rows:6d} local routes={sum(counts):6d} busiest expert {max(counts)} | Triton {ta:6.2f} ms peak {pa:5.2f} GiB | "
                  f"per-expert GEMMs {tb:6.2f} ms peak {pb:5.2f} GiB | time x{tb / ta:.3f} | elements equal {same:.4f}, "
                  f"max |diff| {diff.max().item():.3e} (mean |value| {scale:.3e})")
            sys.stdout.flush()
            del a, b, x, ids, scores


if __name__ == "__main__":
    main()
