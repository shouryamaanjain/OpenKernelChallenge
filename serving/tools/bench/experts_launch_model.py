"""Cost model of one launch of the NVFP4 expert kernel: time against tokens, routes per token and experts.

Run inside okc-serve:
    cd /tmp && PYTHONPATH=/work/serving/wt-next/python python /work/serving/rig/bench/experts_launch_model.py
Synthetic routing, one launch per call (T <= 1024): every token has R local routes; the tokens are dealt over E
experts so that each expert gets T * R / E routes (multiples of 64 here, so every pass is a full 64-token pass).
Prints ms per call, ns per route, and a least-squares fit  time = a + b * passes + c * tokens + d * routes.
"""

import itertools
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H = 32, 256, 4096
NONLOCAL = 200


def main():
    B.hold_gpu_lock()
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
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
    torch.cuda.empty_cache()

    def op(h, ids, w):
        return E.muse_spark_nvfp4_experts(hidden_states=h, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                          w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)

    rows = []
    print("tokens routes/token experts | routes passes | ms per call | ns per route")
    with torch.inference_mode():
        for T, R, NE in itertools.product((256, 512, 1024), (1, 2, 4, 8), (1, 2, 4, 8, 16, 32)):
            if R > NE or (T * R) % (NE * 64):
                continue
            # token t, slot r -> expert (t + r * NE // R) % NE: R distinct experts per token, equal counts
            t = np.arange(T)[:, None]
            r = np.arange(R)[None, :]
            ids = np.full((T, 8), NONLOCAL, dtype=np.int64)
            ids[:, :R] = (t + r * (NE // R)) % NE
            ids_t = torch.from_numpy(ids).to("cuda", torch.int32).contiguous()
            x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            op(x, ids_t, w)
            torch.cuda.synchronize()
            best = 1e9
            for _ in range(12):
                t0 = time.perf_counter()
                op(x, ids_t, w)
                torch.cuda.synchronize()
                best = min(best, time.perf_counter() - t0)
            routes = T * R
            passes = routes // 64
            rows.append((T, R, NE, routes, passes, best))
            print(f"{T:6d} {R:6d} {NE:8d} | {routes:6d} {passes:5d} | {best * 1e3:7.3f} | {best * 1e9 / routes:6.1f}")
            sys.stdout.flush()
    a = np.array([[1.0, p, t, rt] for t, _, _, rt, p, _ in rows])
    y = np.array([b for *_, b in rows]) * 1e6
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    pred = a @ coef
    print(f"fit (us): {coef[0]:.1f} + {coef[1]:.3f} * passes + {coef[2] * 1e3:.1f} ns * tokens + {coef[3] * 1e3:.1f} ns * routes; "
          f"max abs error {np.abs(pred - y).max():.1f} us, rms {np.sqrt(((pred - y) ** 2).mean()):.1f} us")
    for ne in (1, 2, 4, 8, 16, 32):
        sel = [i for i, row in enumerate(rows) if row[2] == ne]
        if sel:
            print(f"  experts {ne:2d}: mean ns per route {np.mean([rows[i][5] * 1e9 / rows[i][3] for i in sel]):6.1f} over {len(sel)} shapes")


if __name__ == "__main__":
    main()
