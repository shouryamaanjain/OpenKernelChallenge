"""Where a borrower's extra time goes in per-pass expert lending (rig-only, single GPU; trees with the IPC pull).

    cd /tmp && PYTHONPATH=/work/serving/wt-g/python python /work/serving/rig/bench/lending_pieces.py
For a 16,384-row pass and a borrowed expert with n routes (n = 1100, 2880, 7320), each piece on its own, best of
several, synchronized around it: the pack kernel, the row gather, the expert kernel on the packed rows, the
index_add_ into the partial, the two scale writes, the local copy of the expert's weights; the tree's whole
`_borrowed_outputs`; and a donor's mask.
For reference, what the same n routes cost INSIDE a main call (they join a rank's own ~16K routes as one more hot
local expert): main call with them minus main call without. That is what a single-call design would pay.
"""
import sys
import time
import types

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H, T = 32, 256, 4096, 16384


def timed(fn, reps=12):
    out = fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3, out


def main():
    B.hold_gpu_lock()
    from sglang.kernels.ops.moe import muse_spark_expert_lending as ops
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    from sglang.srt.layers.muse_spark import muse_spark_expert_lending as lending
    from sglang.test import test_marlin_utils as TMU

    raw = []
    orig = TMU.make_nvfp4_weight_and_ref

    def recording(n, k, dtype, *a, **kw):
        p, s, g, ref = orig(n, k, dtype, *a, **kw)
        raw.append((p.clone(), s.clone(), g.clone()))
        return p, s, g, ref

    TMU.make_nvfp4_weight_and_ref = recording
    dtype = torch.bfloat16
    layer, post, pre = B.build_layer(L, G, H, H, dtype, 0)
    TMU.make_nvfp4_weight_and_ref = orig
    w13p, w2p = E.pack_muse_spark_nvfp4_experts(
        w13=torch.stack([r[0] for r in raw[:L]]), w13_scale=torch.stack([r[1] for r in raw[:L]]),
        w2=torch.stack([r[0] for r in raw[L:]]), w2_scale=torch.stack([r[1] for r in raw[L:]]))
    s13 = (torch.stack([r[2] for r in raw[:L]]).float() * 128.0).contiguous()
    s2 = (torch.stack([r[2] for r in raw[L:]]).float() * 128.0).contiguous()
    postw = post._get_effective_weight().float().contiguous()
    del raw, layer
    experts = types.SimpleNamespace(experts_w13=w13p, experts_w2=w2p)
    scratch = lending.scratch_for(experts)
    scratch.w13.copy_(w13p)
    scratch.w2.copy_(w2p)
    scratch.w13_scale.copy_(s13)
    scratch.w2_scale.copy_(s2)
    g = torch.Generator(device="cuda").manual_seed(0)

    def kernel(x, ids, w, local_start=0):
        return E.muse_spark_nvfp4_experts(
            hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2,
            post_norm_weight=postw, local_start=local_start)

    with torch.inference_mode():
        x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
        w = torch.rand((T, 8), device="cuda") + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        partial = torch.zeros((T, H), device="cuda", dtype=dtype)
        # A rank's own load: one local route (experts 0..30, uniform) on every row, in column 0; the other columns
        # hold far-away ids. Expert 31 stays free for the routes under test.
        own = torch.full((T, 8), 100, dtype=torch.int32, device="cuda")
        own[:, 0] = torch.randint(0, 31, (T,), generator=g, device="cuda", dtype=torch.int32)
        t_main, _ = timed(lambda: kernel(x, own, w))
        print(f"main call, {T} rows with one local route each over 31 experts: {t_main:.3f} ms "
              f"({t_main / T * 1e6:.0f} ns per route)", flush=True)
        t_copy, _ = timed(lambda: (scratch.w13[0].copy_(w13p[5]), scratch.w2[0].copy_(w2p[5])))
        t_scale, _ = timed(lambda: (scratch.w13_scale.__setitem__(0, s13[5]), scratch.w2_scale.__setitem__(0, s2[5])))
        scratch.w13.copy_(w13p)
        scratch.w2.copy_(w2p)
        scratch.w13_scale.copy_(s13)
        scratch.w2_scale.copy_(s2)
        print(f"local copy of one expert {t_copy * 1e3:.0f} us | two scale writes {t_scale * 1e3:.0f} us", flush=True)
        for n in (1100, 2880, 7320):
            # the borrowed expert (id 200) on n random rows, in column 3
            ids = own.clone()
            rows_with = torch.randperm(T, generator=g, device="cuda")[:n]
            ids[rows_with, 3] = 200
            loan = lending.Loan(expert=200, donor=6, borrower=0, split=8)
            t_pack, (rows, pids, pw) = timed(
                lambda: ops.pack_borrowed_rows(ids, w, expert=200, split=8, num_slots=n))
            t_gather, sub_x = timed(lambda: x.index_select(0, rows))
            t_kernel, outputs = timed(lambda: kernel(sub_x, pids, pw))
            t_add, _ = timed(lambda: partial.index_add_(0, rows, outputs))
            t_whole, _ = timed(lambda: lending._borrowed_outputs(
                hidden_states=x, topk_ids=ids, topk_weights=w, loan=loan, num_slots=n, scratch=scratch,
                post_norm_weight=postw))
            t_mask, _ = timed(lambda: ops.mask_lent_routes(ids, [(200, 5)]))
            # the same routes as local expert 31 of the main call
            inside = own.clone()
            inside[rows_with, 3] = 31
            t_inside, _ = timed(lambda: kernel(x, inside, w))
            print(f"borrowed expert with {n:5d} routes: pack {t_pack * 1e3:.0f} us | row gather {t_gather * 1e3:.0f} us | "
                  f"kernel on the packed rows {t_kernel:.3f} ms ({t_kernel / n * 1e6:.0f} ns per route) | index_add_ "
                  f"{t_add * 1e3:.0f} us | sum {t_pack + t_gather + t_kernel + t_add:.3f} ms; _borrowed_outputs {t_whole:.3f} ms | "
                  f"inside the main call {t_inside - t_main:.3f} ms ({(t_inside - t_main) / n * 1e6:.0f} ns per route) | "
                  f"a donor's mask {t_mask * 1e3:.0f} us", flush=True)


if __name__ == "__main__":
    main()
