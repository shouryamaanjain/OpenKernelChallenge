#!/usr/bin/env python3
"""ladder helper (b127): compare two L2r draft dumps (rank0.bin) step by step: batch-size sequence, first differing step,
and whether the steps agree exactly over the common prefix.  python3 -I rungcmp.py DIR_A DIR_B"""
import struct, sys
import numpy as np


def read_bin(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        (k,) = struct.unpack_from("<i", data, i)
        if i + 4 + 8 * k > len(data):
            break
        out.append(np.frombuffer(data, dtype=np.int64, count=k, offset=i + 4))
        i += 4 + 8 * k
    return out


a, b = (read_bin(d + "/rank0.bin") for d in sys.argv[1:3])
ba = [len(x) // 8 for x in a]
bb = [len(x) // 8 for x in b]
print(f"steps {len(a)} v {len(b)}; rows {sum(ba)} v {sum(bb)}")
first = next((i for i in range(min(len(a), len(b))) if len(a[i]) != len(b[i]) or not np.array_equal(a[i], b[i])), None)
print("first differing step:", first)
if first is not None:
    print("bs around it A:", ba[max(0, first - 5):first + 10])
    print("bs around it B:", bb[max(0, first - 5):first + 10])
    print("rows before it:", sum(ba[:first]), "A bs histogram after:", np.bincount(ba[first:]).tolist(), "B:", np.bincount(bb[first:]).tolist())
if first is not None and len(a[first]) == len(b[first]):
    ra = sorted(map(tuple, a[first].reshape(-1, 8).tolist())); rb = sorted(map(tuple, b[first].reshape(-1, 8).tolist()))
    print("step", first, "rows are a permutation of each other:", ra == rb)
    print(" A rows:", a[first].reshape(-1, 8)[:, :3].tolist(), " B rows:", b[first].reshape(-1, 8)[:, :3].tolist())
    # per-request view: count of steps until the batch sizes diverge
    k = next((i for i in range(first, min(len(a), len(b))) if len(a[i]) != len(b[i])), None)
    print("first step with a different batch size:", k)
    same_sets = sum(1 for i in range(first, k or first) if sorted(map(tuple, a[i].reshape(-1, 8).tolist())) == sorted(map(tuple, b[i].reshape(-1, 8).tolist())))
    print(f"steps {first}..{k}: identical as multisets of rows in {same_sets} of {(k or first) - first}")
