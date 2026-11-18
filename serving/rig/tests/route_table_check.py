"""The route-row layout against numpy, and the scratch's state after route-row calls (rig-only, single GPU).

    cd /tmp && PYTHONPATH=<tree with the grouped route-row layout>/python python /work/serving/rig/tests/route_table_check.py
Calls the route-row build with a route table of its own and checks every field: a token's launch (start //
fill), the launches' first tokens, each launch's rows grouped by local expert in ascending id and token order
(ids, weights, tokens; unused rows -1), every token's row list, the per-launch expert counts. Cases: recorded
routing, launches of exactly MAXM - 8 .. MAXM rows, a token without local routes opening launch 1, one expert on
~20,000 rows, every route local (several launches), no local route, ids masked to -1, 1,025 and odd token counts.
Then: after a route-row call and two decode-size calls without a local route, both copies of the row scratch
must be all sentinel again (the dump row aside), i.e. every row a launch wrote was restored.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H, K = 32, 256, 4096, 8
B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E  # noqa: E402
from sglang.test import test_marlin_utils as TMU  # noqa: E402

MAXM, FILL, CHUNK = E._MAX_ROWS_PER_LAUNCH, E._LAUNCH_FILL_ROWS, E._LAYOUT_CHUNK_TOKENS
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
dev = torch.device("cuda", 0)
scratch = E.muse_spark_nvfp4_experts_scratch(dev)
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(11)


def window(T):
    s = int(rng.integers(0, routes.shape[0] - T))
    return np.asarray(routes[s : s + T, int(rng.integers(1, 61)), :]).astype(np.int64)


def with_local_counts(T, counts, local_start):
    """ids [T, 8] with exactly counts[t] local routes on token t (distinct experts per token)."""
    ids = np.zeros((T, K), dtype=np.int64)
    for t in range(T):
        loc = rng.permutation(L)[: counts[t]] + local_start
        far = (rng.permutation(G - L)[: K - counts[t]] + local_start + L) % G
        ids[t] = rng.permutation(np.concatenate([loc, far]))
    return ids


def run(ids_np, local_start):
    T = ids_np.shape[0]
    x = pre(torch.randn((T, H), device=dev, dtype=dtype)).contiguous()
    w = torch.rand((T, K), device=dev) + 0.1
    w = (w / w.sum(-1, keepdim=True)).float().contiguous()
    ids = torch.from_numpy(ids_np).to(device=dev, dtype=torch.int32).contiguous()
    table = torch.full((E._route_table_ints(T),), -7, dtype=torch.int32, device=dev)
    out = torch.empty_like(x)
    variant, flags = E._variant(T)
    assert variant == "route_rows"
    E._jit_module(variant, flags).forward(
        x, ids, w, table, w13p, w2p, s13, s2, postw, scratch.inter, scratch.zbuf, scratch.token_tiles,
        scratch.inter_tiles, scratch.prev_routes, scratch.ctrl, out, local_start, scratch.num_blocks)
    torch.cuda.synchronize()
    return table.cpu().numpy(), w.cpu().numpy(), out


def check(name, ids_np, local_start):
    T = ids_np.shape[0]
    table, w, out = run(ids_np, local_start)
    n = -(-T * K // FILL)
    rows = n * MAXM
    row_ids, row_w, row_tok = table[:rows], table[rows : 2 * rows].view(np.float32), table[2 * rows : 3 * rows]
    o = 3 * rows
    token_rows = table[o : o + T * K].reshape(T, K); o += T * K
    token_launch = table[o : o + T]; o += T
    launch_tokens = table[o : o + n + 1]; o += n + 1
    launch_counts = table[o : o + n * L].reshape(n, L)
    local = (ids_np >= local_start) & (ids_np < local_start + L)
    per_token = local.sum(1)
    start = np.concatenate([[0], np.cumsum(per_token)[:-1]])
    launch = start // FILL
    errs = []
    if not np.array_equal(token_launch, launch):
        errs.append("token launch")
    used = int(launch.max()) + 1
    want_first = np.full(n + 1, T)
    for l in range(used):
        want_first[l] = int(np.argmax(launch == l))
    if not np.array_equal(launch_tokens, want_first):
        errs.append(f"launch first tokens {launch_tokens.tolist()} vs {want_first.tolist()}")
    want_ids = np.full(rows, -1); want_w = np.zeros(rows, np.float32); want_tok = np.zeros(rows, np.int64)
    want_rows = np.full((T, K), -1); want_counts = np.zeros((n, L), np.int64)
    tt, kk = np.nonzero(local)  # (token, slot) order
    for l in range(used):
        sel = launch[tt] == l
        t_l, k_l = tt[sel], kk[sel]
        e_l = ids_np[t_l, k_l] - local_start
        order = np.argsort(e_l, kind="stable")
        r = np.empty(order.size, np.int64); r[order] = np.arange(order.size)
        if order.size > MAXM:
            errs.append(f"launch {l} holds {order.size} rows")
        want_ids[l * MAXM + r] = ids_np[t_l, k_l]
        want_w[l * MAXM + r] = w[t_l, k_l]
        want_tok[l * MAXM + r] = t_l
        slot = np.cumsum(local, axis=1)[t_l, k_l] - 1
        want_rows[t_l, slot] = r
        want_counts[l] = np.bincount(e_l, minlength=L)
    live = want_ids >= 0
    if not np.array_equal(row_ids, want_ids):
        errs.append("row ids")
    if not np.array_equal(row_w[live], want_w[live]):
        errs.append("row weights")
    if not np.array_equal(row_tok[live], want_tok[live]):
        errs.append("row tokens")
    if not np.array_equal(token_rows, want_rows):
        errs.append("token row lists")
    if not np.array_equal(launch_counts, want_counts):
        errs.append("launch counts")
    if not bool(torch.isfinite(out.float()).all()):
        errs.append("non-finite output")
    sizes = [int((launch == l).astype(int) @ per_token) for l in range(used)]
    print(f"{name}: tokens {T}, local routes {int(per_token.sum())}, rows per launch {sizes}: "
          + ("ok" if not errs else "FAIL " + "; ".join(errs)), flush=True)
    return not errs


def no_route_call(tokens):
    T = tokens
    x = pre(torch.randn((T, H), device=dev, dtype=dtype)).contiguous()
    w = torch.full((T, K), 0.125, device=dev)
    ids = (torch.arange(K, dtype=torch.int32, device=dev)[None, :] + 40).repeat(T, 1).contiguous()
    E.muse_spark_nvfp4_experts(hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13,
                               w2_scale=s2, post_norm_weight=postw, local_start=0)
    torch.cuda.synchronize()


def scratch_clean():
    rows = E._SCRATCH_ROWS
    bad = 0
    for buf in (scratch.inter, scratch.zbuf):
        v = buf.view(torch.int16).view(2, rows + 1, H)[:, :rows]
        bad += int((v != -1).any(dim=2).sum())
    return bad


ok = True
with torch.inference_mode():
    ok &= check("recorded 16384 rank 3", window(16384), 96)
    ok &= check("recorded 16384 rank 6", window(16384), 192)
    ok &= check("recorded 5000 rank 0", window(5000), 0)
    ok &= check("recorded 1025 rank 2", window(1025), 64)
    ok &= check("recorded 12345 rank 7", window(12345), 224)
    T = FILL + 600
    for last in (8, 7, 1, 0):
        # one local route per token up to start FILL - 1; that token's routes fill launch 0 to FILL - 1 + last rows
        counts = np.ones(T, dtype=np.int64)
        counts[FILL - 1] = last
        ok &= check(f"launch 0 filled to {FILL - 1 + last} of {MAXM} rows", with_local_counts(T, counts, 32), 32)
    T = 6000
    counts = np.full(T, 4, dtype=np.int64)
    k = FILL // 4
    counts[k:] = 1
    counts[: 1] = 4 + FILL % 4  # tokens [0, k) hold exactly FILL routes
    counts[k : k + 3] = 0  # tokens without local routes open launch 1
    ok &= check("a token without local routes opens launch 1", with_local_counts(T, counts, 64), 64)
    one = with_local_counts(20000, np.zeros(20000, dtype=np.int64), 96)
    one[:, 3] = 96 + 9
    ok &= check("one expert on 20,000 rows", one, 96)
    ok &= check("every route local, 4096 tokens", with_local_counts(4096, np.full(4096, 8), 128), 128)
    ok &= check("no local route", with_local_counts(3000, np.zeros(3000, dtype=np.int64), 0), 0)
    m = window(16384).copy()
    m[(m == 37) & (np.arange(16384) % 8 < 5)[:, None]] = -1
    ok &= check("ids masked to -1", m, 32)
    for T2 in (8, 8):
        no_route_call(T2)
    left = scratch_clean()
    print(f"scratch rows not restored after two decode-size calls without a local route: {left}")
    ok &= left == 0
    # the other copy parity: one more route-row launch before the two clean-up calls
    check("recorded 9000 rank 1", window(9000), 32)
    check("recorded 2000 rank 4", window(2000), 128)
    check("recorded 3000 rank 5", window(3000), 160)
    for T2 in (32, 8):
        no_route_call(T2)
    left = scratch_clean()
    print(f"... and after an odd number of launches: {left}")
    ok &= left == 0
print("RESULT:", "PASS" if ok else "FAIL")
