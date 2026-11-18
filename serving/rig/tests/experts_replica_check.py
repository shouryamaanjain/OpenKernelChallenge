"""Decode replicas in the expert op (rig-only, single GPU): the kernel's per-call moves against a CPU reference.

    cd /tmp && PYTHONPATH=<tree>/python python /work/serving/rig/tests/experts_replica_check.py [--cases 40]
Eight simulated ranks: rank r owns global experts 32 r .. 32 r + 31 (distinct weights from a pool of 48) and its
bank holds R more rows, copies of the experts the table gives it. Per step (recorded decode routing of 8 to 256
tokens, plus random routing of 1 to 1,024 tokens with random tables: all three token builds), for every rank:
  off     = the op on the plain 32-row bank;
  bank0   = the op on the 32 + R row bank with an empty table: must equal `off` bit for bit;
  on      = the op with the table;
  explicit = what `on` must compute, built without replicas: the reference rule (one pass over the table, an entry
            routed in the step moves iff D[host] + 1 < D[owner]) picks the moves; the owner's ids of moved experts
            are masked, and the host gets a plain bank whose alias slot (lowest idle slot) holds the moved
            expert's weights and scale, with the moved ids renamed to that slot. `on` must equal it bit for bit.
Then the sum over ranks of `on` against `off`: tokens without a moved route identical on every rank, the others
within rounding. Controls that must fail the bit-for-bit check: the alias slot keeps its own weights; the alias
slot takes the moved weights with its own scale; the owner keeps computing a moved expert.
"""
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
sys.path.insert(0, "/work/serving/rig/analysis")
import moe_bench as B  # noqa: E402
from decode_replica_rule import build_table  # noqa: E402

L, G, H, R = 32, 256, 4096, 8
POOL = 48
ap = argparse.ArgumentParser()
ap.add_argument("--cases", type=int, default=40)
ap.add_argument("--tol", type=float, default=5e-3)
args = ap.parse_args()
B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E  # noqa: E402
from sglang.test import test_marlin_utils as TMU  # noqa: E402

raw = []
orig = TMU.make_nvfp4_weight_and_ref


def recording(n, k, dtype, *a, **kw):
    p, s, g, ref = orig(n, k, dtype, *a, **kw)
    raw.append((p.clone(), s.clone(), g.clone()))
    return p, s, g, ref


TMU.make_nvfp4_weight_and_ref = recording
dtype = torch.bfloat16
layer, post, pre = B.build_layer(L, G, H, H, dtype, 0)
w13_raw, w2_raw = raw[:L], raw[L:]
for _ in range(POOL - L):
    recording(2 * H, H, dtype)
    w13_raw.append(raw.pop())
for _ in range(POOL - L):
    recording(H, H, dtype)
    w2_raw.append(raw.pop())
TMU.make_nvfp4_weight_and_ref = orig
pool13, pool2 = E.pack_muse_spark_nvfp4_experts(
    w13=torch.stack([r[0] for r in w13_raw]), w13_scale=torch.stack([r[1] for r in w13_raw]),
    w2=torch.stack([r[0] for r in w2_raw]), w2_scale=torch.stack([r[1] for r in w2_raw]))
# distinct per-expert scales, so a wrong scale shows
ps13 = (torch.stack([r[2] for r in w13_raw]).float() * 128.0 * (1 + torch.arange(POOL, device="cuda") / 64)).contiguous()
ps2 = (torch.stack([r[2] for r in w2_raw]).float() * 128.0 * (1 + torch.arange(POOL, device="cuda") / 96)).contiguous()
postw = post._get_effective_weight().float().contiguous()
del raw, layer, w13_raw, w2_raw


def pool_of(g):
    return (11 * np.asarray(g) + 5) % POOL


def bank(rows):
    idx = torch.as_tensor(pool_of(rows), device="cuda")
    return pool13[idx].contiguous(), pool2[idx].contiguous(), ps13[idx].contiguous(), ps2[idx].contiguous()


plain = [bank(np.arange(L * r, L * r + L)) for r in range(R)]


def encode(table, slots):
    """[(expert, host)] most popular first -> the op's table and, per host, its hosted experts by replica row."""
    hosted = [[] for _ in range(R)]
    t = np.zeros(E.REPLICA_TABLE_INTS, dtype=np.int32)
    t[0] = len(table)
    for i, (e, h) in enumerate(table):
        t[1 + i] = e | h << 8 | (L + len(hosted[h])) << 16
        hosted[h].append(e)
        assert len(hosted[h]) <= slots and h != e // L
    return torch.from_numpy(t).cuda(), hosted


def reference(ids_np, table):
    """The moves of a step: {expert: host}, and per host {expert: alias slot}."""
    touched = np.zeros(G, dtype=bool)
    touched[ids_np[(ids_np >= 0) & (ids_np < G)]] = True
    own = touched.reshape(R, L)
    d = own.sum(1)
    moved, alias, lent = {}, [dict() for _ in range(R)], [set() for _ in range(R)]
    for e, h in table:
        o = e // L
        if touched[e] and d[h] + 1 < d[o]:
            d[o] -= 1
            d[h] += 1
            moved[e] = h
            lent[o].add(e % L)
            taken = set(alias[h].values())
            alias[h][e] = min(s for s in range(L) if (not own[h, s] or s in lent[h]) and s not in taken)
    return moved, alias, d


def run(x, ids_np, wts, bk, local_start, table=None):
    ids = torch.from_numpy(np.ascontiguousarray(ids_np)).to(device="cuda", dtype=torch.int32)
    out = E.muse_spark_nvfp4_experts(
        hidden_states=x, topk_ids=ids, topk_weights=wts, w13=bk[0], w2=bk[1], w13_scale=bk[2], w2_scale=bk[3],
        post_norm_weight=postw, local_start=local_start, replica_table=table)
    torch.cuda.synchronize()
    return out


def explicit(x, ids_np, wts, r, moved, alias, control=None):
    """Rank r's output with the step's moves applied by hand on a plain bank."""
    ids2 = ids_np.copy()
    rows = np.arange(L * r, L * r + L)
    srows = rows.copy()
    for e, h in moved.items():
        if e // L == r and control != "owner keeps":
            ids2[ids_np == e] = -2
    for e, a in alias[r].items():
        ids2[ids_np == L * r + a] = -2  # (a lent slot's own routes: already masked; an idle one has none)
        ids2[ids_np == e] = L * r + a
        if control != "own weights":
            rows[a] = e
        if control is None or control == "owner keeps":
            srows[a] = e
    i13, i2 = torch.as_tensor(pool_of(rows), device="cuda"), torch.as_tensor(pool_of(srows), device="cuda")
    bk = (pool13[i13].contiguous(), pool2[i13].contiguous(), ps13[i2].contiguous(), ps2[i2].contiguous())
    return run(x, ids2, wts, bk, L * r)


dec = np.load("/work/serving/rig/real/analysis/routes_night1.npy", mmap_mode="r")
place = np.load("/work/serving/rig/real/analysis/routes_long_place1.npy", mmap_mode="r")
rng = np.random.default_rng(11)
gen = torch.Generator(device="cpu").manual_seed(11)
steps = []  # (name, ids [T, 8], table [(e, h)], slots)
for ci in range(args.cases):
    slots = (2, 4)[ci % 2]
    li = int(rng.integers(0, 60))
    pop = np.bincount(np.asarray(place[:16384, 1 + li]).reshape(-1).astype(np.int64), minlength=G)
    nreq = (1, 4, 1, 3, 16, 32, 2, 9)[ci % 8]
    pos = rng.integers(0, dec.shape[0] - 8, size=nreq)
    ids = np.concatenate([np.asarray(dec[p : p + 8, 1 + li]).astype(np.int64) for p in pos])
    steps.append((f"recorded layer {li}, {8 * nreq} tokens, R={slots}", ids, build_table(pop, slots), slots))
for ci in range(args.cases):
    slots = (1, 2, 3, 4)[ci % 4]
    T = int(rng.choice([1, 2, 5, 8, 9, 17, 32, 33, 64, 128, 256, 600, 801, 1024]))
    # skewed random routing: a few ranks take most routes, so many entries move (also onto lent slots)
    hot = rng.permutation(R)[: int(rng.integers(1, 4))]
    p = np.full(G, 0.2 / G)
    for h in hot:
        p[L * h : L * h + L] += 0.8 / (len(hot) * L)
    ids = np.stack([rng.choice(G, size=8, replace=False, p=p / p.sum()) for _ in range(T)])
    if ci % 5 == 0:
        ids[rng.random(ids.shape) < 0.1] = -2
    pop = np.bincount(ids[ids >= 0], minlength=G) + rng.random(G)
    steps.append((f"random, {T} tokens, R={slots}", ids, build_table(pop, slots), slots))

bad = 0
stats = {"moves": 0, "steps with a move": 0, "max err": 0.0, "controls caught": 0, "controls run": 0}
with torch.inference_mode():
    for name, ids_np, table, slots in steps:
        T = ids_np.shape[0]
        x = pre(torch.randn((T, H), generator=gen).to(device="cuda", dtype=dtype)).contiguous()
        wts = torch.rand((T, 8), generator=gen).to("cuda") + 0.1
        wts = (wts / wts.sum(-1, keepdim=True)).float().contiguous()
        tab, hosted = encode(table, slots)
        moved, alias, d = reference(ids_np, table)
        d0 = np.bincount(np.unique(ids_np[ids_np >= 0]) // L, minlength=R)
        stats["moves"] += len(moved)
        stats["steps with a move"] += bool(moved)
        sum_off = torch.zeros((T, H), device="cuda")
        sum_on = torch.zeros((T, H), device="cuda")
        ok = True
        why = []
        for r in range(R):
            rows = np.concatenate([np.arange(L * r, L * r + L), hosted[r], np.zeros(slots - len(hosted[r]), dtype=int)])
            bk = bank(rows.astype(np.int64))
            off = run(x, ids_np, wts, plain[r], L * r)
            bank0 = run(x, ids_np, wts, bk, L * r)
            on = run(x, ids_np, wts, bk, L * r, tab)
            exp = explicit(x, ids_np, wts, r, moved, alias)
            if not torch.equal(off, bank0):
                ok = False
                why.append(f"rank {r}: empty table differs from the plain bank")
            if not torch.equal(on, exp):
                ok = False
                why.append(f"rank {r}: differs from the explicit moves ({int((on != exp).any(1).sum())} rows)")
            if not bool(torch.isfinite(on.float()).all()):
                ok = False
                why.append(f"rank {r}: not finite")
            involved = any(e // L == r for e in moved) or bool(alias[r])
            if not involved and not torch.equal(on, off):
                ok = False
                why.append(f"rank {r}: no move here, yet on differs from off")
            for control in ("own weights", "own scale", "owner keeps"):
                relevant = bool(alias[r]) if control != "owner keeps" else any(e // L == r for e in moved)
                if relevant:
                    stats["controls run"] += 1
                    stats["controls caught"] += not torch.equal(on, explicit(x, ids_np, wts, r, moved, alias, control))
            sum_off += off.float()
            sum_on += on.float()
        moved_tok = np.isin(ids_np, list(moved)).any(1)
        err = ((sum_on - sum_off).norm(dim=1) / sum_off.norm(dim=1).clamp(min=1e-30)).cpu().numpy()
        if moved_tok.size and (~moved_tok).any() and err[~moved_tok].max() != 0:
            ok = False
            why.append("a token without a moved route changed")
        mx = float(err.max()) if err.size else 0.0
        stats["max err"] = max(stats["max err"], mx)
        if mx > args.tol:
            ok = False
            why.append(f"sum over ranks off by {mx:.1e}")
        bad += not ok
        print(f"{name}: experts per rank {d0.tolist()} -> {d.tolist()}, moved {len(moved)}, "
              f"largest row error of the rank sum {mx:.1e} | {'ok' if ok else 'FAIL: ' + '; '.join(why)}", flush=True)
print(f"RESULT: {len(steps)} steps, {bad} failed | {stats}")
