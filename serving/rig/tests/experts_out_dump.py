"""Dump the JIT NVFP4 expert kernel's output on fixed seeded inputs, to compare two trees bit for bit.

    PYTHONPATH=<tree>/python python experts_out_dump.py OUT.pt        (inside okc-serve, cwd /tmp)
    python experts_out_dump.py --diff A.pt B.pt
"""
import sys

import torch

if sys.argv[1] == "--diff":
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    ok = True
    for k in a:
        same = torch.equal(a[k], b[k])
        ok &= same
        print(f"tokens {k}: {'bit-identical' if same else 'DIFFERENT'}")
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E  # noqa: E402
from sglang.test import test_marlin_utils as TMU  # noqa: E402

L, G, H = 32, 256, 4096
raw = []
orig = TMU.make_nvfp4_weight_and_ref


def recording(n, k, dtype, *a, **kw):
    p, s, g, ref = orig(n, k, dtype, *a, **kw)
    raw.append((p.clone(), s.clone(), g.clone()))
    return p, s, g, ref


TMU.make_nvfp4_weight_and_ref = recording
layer, post, pre = B.build_layer(L, G, H, H, torch.bfloat16, 0)
TMU.make_nvfp4_weight_and_ref = orig
w13p, w2p = E.pack_muse_spark_nvfp4_experts(
    w13=torch.stack([r[0] for r in raw[:L]]), w13_scale=torch.stack([r[1] for r in raw[:L]]),
    w2=torch.stack([r[0] for r in raw[L:]]), w2_scale=torch.stack([r[1] for r in raw[L:]]))
s13 = (torch.stack([r[2] for r in raw[:L]]).float() * 128.0).contiguous()
s2 = (torch.stack([r[2] for r in raw[L:]]).float() * 128.0).contiguous()
postw = post._get_effective_weight().float().contiguous()
out = {}
gen = torch.Generator(device="cuda").manual_seed(7)
with torch.inference_mode():
    for tokens in (1, 8, 24, 32, 100, 256, 1024, 3000, 16384):
        x = pre(torch.randn((tokens, H), device="cuda", dtype=torch.bfloat16, generator=gen)).contiguous()
        ids = torch.randint(0, G, (tokens, 8), device="cuda", dtype=torch.int32, generator=gen)
        w = torch.rand((tokens, 8), device="cuda", generator=gen) + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        out[tokens] = E.muse_spark_nvfp4_experts(hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                                 w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0).cpu()
torch.save(out, sys.argv[1])
print("saved", sys.argv[1], {k: tuple(v.shape) for k, v in out.items()})
