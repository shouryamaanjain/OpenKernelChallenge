"""Edge cases of the expert op's multi-launch path (calls above 1,024 tokens), dumped to compare two trees.

    PYTHONPATH=<tree>/python python experts_rows_cases.py OUT.pt          (inside okc-serve, cwd /tmp)
    python experts_rows_cases.py --diff REF.pt NEW.pt [--tol 1e-4]
Two trees that cut a call into launches differently agree bit for bit on every route whose expert takes the same
path (small-count or wide-tile) in both, and to bf16 rounding on the others (an expert with fewer than 9 routes
in a launch takes the small-count path: e.g. the last token or two of a call that land in a launch of their own).
So a case passes when the relative L2 error over all rows is <= --tol and no row is off by more than 100 x tol;
a route read from the wrong row or summed into the wrong token is off by O(1).
"""
import sys

import numpy as np
import torch

if sys.argv[1] == "--diff":
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 1e-4
    ok = True
    for k in a:
        same = torch.equal(a[k], b[k])
        x, y = a[k].float(), b[k].float()
        rel = float((x - y).norm() / x.norm().clamp_min(1e-30))
        worst = float(((x - y).norm(dim=1) / x.norm(dim=1).clamp_min(1e-30)).max())
        bad = (a[k] != b[k]).any(dim=1).nonzero().flatten().tolist()
        good = rel <= tol and worst <= 100 * tol
        ok &= good
        where = f"rows {bad}" if len(bad) <= 8 else f"{len(bad)} rows from {bad[0]} to {bad[-1]}"
        print(f"{k}: {'bit-identical' if same else f'{where} of {a[k].shape[0]} differ, rel L2 {rel:.2e}, worst row {worst:.2e}'}"
              f"{'' if good else '  <-- FAIL'}")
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
gen = torch.Generator(device="cuda").manual_seed(11)
rng = np.random.default_rng(11)


def run(ids_np, local_start=0):
    T = ids_np.shape[0]
    ids = torch.from_numpy(ids_np).to(device="cuda", dtype=torch.int32).contiguous()
    x = pre(torch.randn((T, H), device="cuda", dtype=dtype, generator=gen)).contiguous()
    w = torch.rand((T, 8), device="cuda", generator=gen) + 0.1
    w = (w / w.sum(-1, keepdim=True)).float().contiguous()
    out = E.muse_spark_nvfp4_experts(hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                     w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=local_start)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(out.float()).all())
    return out.cpu()


def all_local(T):
    # every slot local: 8 distinct local experts per token, each expert 256 routes per 1,024 tokens
    base = np.arange(8)[None, :] * 4 + rng.integers(0, 4, size=(T, 8))
    return (base + rng.integers(0, 32, size=(T, 1))) % 32


def uniform(T, k_local):
    # exactly k_local local slots per token (distinct local experts), at random slot positions; the rest remote
    ids = np.zeros((T, 8), dtype=np.int64)
    for t in range(T):
        slots = rng.permutation(8)
        ids[t, slots[:k_local]] = rng.permutation(32)[:k_local]
        ids[t, slots[k_local:]] = 32 + rng.permutation(224)[: 8 - k_local]
    return ids


cases = {}
with torch.inference_mode():
    for T in (1025, 2048, 5000):
        cases[f"every slot local, {T} tokens"] = run(all_local(T))
    for T in (1025, 3072, 16384):
        cases[f"4 local slots per token, {T} tokens"] = run(uniform(T, 4))
    ids = np.full((16384, 8), 200, dtype=np.int64)
    ids[:, 3] = 5
    cases["one expert takes a route of each of 16,384 tokens"] = run(ids)
    ids = np.full((4096, 8), 200, dtype=np.int64)
    cases["no local route, 4,096 tokens"] = run(ids)
    ids = np.full((2048, 8), 200, dtype=np.int64)
    ids[1500:, :] = all_local(548)
    cases["local routes only in the last 548 of 2,048 tokens"] = run(ids)
    ids = np.full((3000, 8), 200, dtype=np.int64)
    ids[:1100, :] = all_local(1100)
    cases["local routes only in the first 1,100 of 3,000 tokens"] = run(ids)
    cases["every slot local, 2,048 tokens, local experts 96..127"] = run(all_local(2048) + 96, local_start=96)
    # 8,185 routes then a token with 8 (a launch filled to its last row), then sparse routing
    ids = np.full((6000, 8), 200, dtype=np.int64)
    ids[:1023, :] = all_local(1023)
    ids[1023, 0] = 7
    ids[1024, :] = all_local(1)[0]
    ids[1025:, :] = uniform(4975, 1)
    cases["a launch filled to its last row, then 1 local slot per token"] = run(ids)
    cases["1 local slot per token, 16,384 tokens"] = run(uniform(16384, 1))
    mix = np.concatenate([uniform(3000, 0), uniform(3000, 2), all_local(1000), uniform(2000, 1), uniform(1000, 7)])
    cases["mixed densities, 10,000 tokens"] = run(mix)
    cases["random routing over 256 experts, 12,000 tokens"] = run(
        np.stack([rng.permutation(256)[:8] for _ in range(12000)]))
torch.save(cases, sys.argv[1])
print("saved", sys.argv[1], len(cases), "cases")
