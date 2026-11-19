"""audit-final: independent GPU edge test of the PL9q31 lookup at the production width W=131072.

Checks (all must print OK):
 1. keys: best[0]/best[1] from the two _lookup_tile launches equal a CPU brute force, incl. ring wrap (end >= W),
    short rows (end < 3), OOV (-1) cells, padding rows (row 0).
 2. state: after every substitute_lookup call both rows of `best` are -1 everywhere (row 0 untouched = -1).
 3. determinism: eager calls and CUDA-graph replays give bit-identical proposals; a batch run after a different
    batch equals the same batch run on a fresh `best` (no carry-over); vetoed batch (greedy tag 2) leaves `out`
    unchanged and `best` reset.
"""
import numpy as np
import torch

from sglang.kernels.ops.speculative import dflash

torch.manual_seed(0)
rng = np.random.default_rng(1234)
dev = "cuda"
W = dflash.W
ROWS_POOL = 41  # odd like the server's size + 1
BS = 32
SLOTS = 7
K = 16
VOCAB = 40


def make_stream(kind, L):
    if kind == 0:
        s = rng.integers(0, VOCAB, L)
    elif kind == 1:  # periodic
        per = rng.integers(3, 50)
        base = rng.integers(0, VOCAB, per)
        s = np.resize(base, L)
    else:  # random with copied spans
        s = list(rng.integers(0, VOCAB, min(L, 64)))
        while len(s) < L:
            if rng.random() < 0.5 and len(s) > 20:
                at = int(rng.integers(0, len(s) - 5))
                n = int(rng.integers(3, 30))
                s.extend(s[at : at + n])
            else:
                s.extend(rng.integers(0, VOCAB, int(rng.integers(1, 10))))
        s = np.array(s[:L])
    s = np.array(s, dtype=np.int64)
    oov = rng.random(L) < 0.002
    s[oov] = -1
    return s


def ring_of(stream):
    L = len(stream)
    ring = np.full(W, -1, dtype=np.int32)
    lo = max(0, L - W)
    pos = np.arange(lo, L)
    ring[pos & (W - 1)] = stream[lo:L]
    return ring


def cpu_keys(stream):
    end = len(stream) - 1
    lo = max(0, end + 1 - W)
    keys = []
    if end < lo + 2:
        return -1, -1
    i = np.arange(lo + 2, end)
    if len(i) == 0:
        return -1, -1
    hit = stream[i] == stream[end]
    length = np.zeros(len(i), dtype=np.int64)
    alive = hit.copy()
    for d in range(16):
        p = i - d
        ok = alive & (p >= lo) & (end - d >= lo)
        same = np.zeros(len(i), dtype=bool)
        if end - d >= lo:
            same[ok] = stream[p[ok]] == stream[end - d]
        # length = first depth where (valid & equal) fails, 16 if none
        newly_fail = alive & ~same
        length[newly_fail] = d
        alive = alive & same
    length[alive] = 16
    length[~hit] = 0
    k = np.where(length >= 3, length * W + (i - lo), -1)
    k1 = int(k.max()) if len(k) else -1
    if k1 < 0:
        return -1, -1
    below = k[k < k1]
    k2 = int(below.max()) if len(below) and below.max() >= 0 else -1
    return k1, k2


def build(seed_kinds):
    hist = torch.full((ROWS_POOL, W), -1, dtype=torch.int32)
    streams = {}
    lens = [1, 2, 3, 5, 40, 300, 5000, W - 1, W, W + 1, W + 2, W + 777, 2 * W + 5, 3 * W - 3]
    for r in range(1, ROWS_POOL):
        L = lens[r % len(lens)] if r < 20 else int(rng.integers(4, 20000))
        s = make_stream(seed_kinds[r % len(seed_kinds)], L)
        streams[r] = s
        hist[r] = torch.from_numpy(ring_of(s))
    return hist.to(dev), streams


def batch(row_ids, streams, n_pad):
    rows = torch.tensor(list(row_ids) + [0] * n_pad, dtype=torch.int64, device=dev)
    pos = torch.zeros((len(rows), 8), dtype=torch.int64, device=dev)
    for b, r in enumerate(row_ids):
        pos[b] = len(streams[r]) - 1 + torch.arange(8, device=dev)
    anchors = pos[:, 0]
    bs = len(rows)
    out = torch.randint(0, VOCAB, (bs, SLOTS), dtype=torch.int64, device=dev)
    scores = torch.randn((bs, SLOTS, K, K), dtype=torch.float32, device=dev) * 3
    greedy = torch.ones(bs, dtype=torch.uint8, device=dev)
    return rows, anchors, out, scores, greedy


def main():
    fails = 0
    hist, streams = build([0, 1, 2])
    best = hist.new_full((2, ROWS_POOL), -1)
    # ---- 1. keys
    for trial in range(4):
        row_ids = rng.permutation(np.arange(1, ROWS_POOL))[: BS - 4]
        rows, anchors, out, scores, greedy = batch(row_ids, streams, 4)
        grid = (len(rows), triton_cdiv(W, 128))
        dflash._lookup_tile[grid](hist, rows, anchors, best, anchors.stride(0), W, 128)
        dflash._lookup_tile[grid](hist, rows, anchors, best[1], anchors.stride(0), W, 128, best)
        torch.cuda.synchronize()
        bc = best.cpu().numpy()
        for r in row_ids:
            k1, k2 = cpu_keys(streams[int(r)])
            if (bc[0, r], bc[1, r]) != (k1, k2):
                fails += 1
                print("KEY MISMATCH row", r, "len", len(streams[int(r)]), (bc[0, r], bc[1, r]), (k1, k2))
        if bc[0, 0] != -1 or bc[1, 0] != -1:
            fails += 1
            print("ROW 0 TOUCHED")
        best.fill_(-1)
    print("1 keys:", "OK" if fails == 0 else f"FAIL {fails}")

    # ---- 2/3. state + determinism, eager
    f0 = fails
    batches = []
    for trial in range(6):
        row_ids = rng.permutation(np.arange(1, ROWS_POOL))[: BS - 3]
        batches.append(batch(row_ids, streams, 3))
    ref = []
    for rows, anchors, out, scores, greedy in batches:
        o = out.clone()
        dflash.substitute_lookup(hist, rows, anchors, best, o, greedy, scores)
        torch.cuda.synchronize()
        if (best != -1).any():
            fails += 1
            print("BEST NOT RESET (eager)")
        ref.append(o.clone())
    # fresh best per batch must give the same proposals (no carry-over)
    for (rows, anchors, out, scores, greedy), r0 in zip(batches, ref):
        fresh = hist.new_full((2, ROWS_POOL), -1)
        o = out.clone()
        dflash.substitute_lookup(hist, rows, anchors, fresh, o, greedy, scores)
        if not torch.equal(o, r0):
            fails += 1
            print("CARRY-OVER: fresh best differs")
    subs = sum(int((r != b[2]).any(1).sum()) for r, b in zip(ref, batches))
    print("2/3 eager state+fresh:", "OK" if fails == f0 else f"FAIL {fails - f0}", "rows substituted", subs)

    # vetoed batch
    f0 = fails
    rows, anchors, out, scores, greedy = batches[0]
    g2 = greedy.clone().fill_(2)
    o = out.clone()
    dflash.substitute_lookup(hist, rows, anchors, best, o, g2, scores)
    torch.cuda.synchronize()
    if not torch.equal(o, out) or (best != -1).any():
        fails += 1
        print("VETO FAIL")
    print("3 veto:", "OK" if fails == f0 else "FAIL")

    # ---- graph replay determinism
    f0 = fails
    rows, anchors, out, scores, greedy = batches[1]
    s_rows, s_anch_full = rows.clone(), torch.zeros((len(rows), 8), dtype=torch.int64, device=dev)
    s_anch_full[:, 0] = anchors
    s_anch = s_anch_full[:, 0]
    s_out, s_scores, s_greedy = out.clone(), scores.clone(), greedy.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            dflash.substitute_lookup(hist, s_rows, s_anch, best, s_out, s_greedy, s_scores)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dflash.substitute_lookup(hist, s_rows, s_anch, best, s_out, s_greedy, s_scores)
    for it in range(300):
        rb = batches[it % len(batches)]
        s_rows.copy_(rb[0]); s_anch_full[:, 0].copy_(rb[1]); s_out.copy_(rb[2])
        s_scores.copy_(rb[3]); s_greedy.copy_(rb[4])
        g.replay()
        torch.cuda.synchronize()
        if not torch.equal(s_out, ref[it % len(batches)]):
            fails += 1
            print("GRAPH MISMATCH at", it)
            break
        if (best != -1).any():
            fails += 1
            print("BEST NOT RESET (graph) at", it)
            break
    print("3 graph replay x300:", "OK" if fails == f0 else "FAIL")
    print("ALL", "OK" if fails == 0 else f"FAIL {fails}")


def triton_cdiv(a, b):
    return (a + b - 1) // b


if __name__ == "__main__":
    main()
