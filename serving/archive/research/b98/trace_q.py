#!/usr/bin/env python3
"""CPU only: checks of a quarter-scale allocation recording (shim RIG_ALLOC_TRACE) before it is replayed at --scale 4.
    trace_q.py ALLOC_DIR RANK [--part 4096] [--scale 4]
1. Stock Marlin scratch: blocks of exactly R x 64 KiB (cache2) or R x 128 KiB (cache13) for R = a part's or a
   one-part pass's rows. The judge's 32-expert ranks never allocate them (static scratch of the persistent kernel).
2. Row-independent blocks: sizes (>= 256 KiB) allocated in the largest pass that also occur in passes of other row
   counts; the replay scales every block >= 256 KiB by --scale, so these are over-scaled. Their bytes live at the full
   pass's live peak, recorded and as replayed (row-independent = shared by >= 2 one-part passes of different rows).
"""
import argparse
import collections
import glob
import pickle

K, M, G = 1024, 2.0**20, 2.0**30


def load(directory, rank):
    path = sorted(glob.glob(f"{directory}/alloc-*.pkl"))[rank]
    chunks = []
    with open(path, "rb") as f:
        while True:
            try:
                chunks.append(pickle.load(f))
            except EOFError:
                return path, chunks


def parts_of(rows, part, min_part):
    cuts = [c for c in range(part, rows, part) if rows - c >= min_part]
    edges = [0, *cuts, rows]
    return [b - a for a, b in zip(edges, edges[1:])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("rank", type=int)
    ap.add_argument("--part", type=int, default=4096)
    ap.add_argument("--min-part", type=int, default=1024)
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--bf16-min", type=int, default=0, help="rows from which the BF16 layer runs by expert (parts below it run the "
                    "stock fused Triton BF16 path, whose scratch has the same 64 / 128 KiB-a-row sizes: counted apart)")
    a = ap.parse_args()
    path, chunks = load(a.dir, a.rank)
    passes = [(i, rows, ev) for i, (kind, rows, _al, _re, ev) in enumerate(chunks) if kind == "pass"]
    print(f"{path}: {len(passes)} recorded passes, rows {sorted(r for _, r, _ in passes)}")
    sizes_by_rows = collections.defaultdict(set)
    for _, rows, ev in passes:
        for action, _addr, size, _st, _pool in ev:
            if action == "alloc" and size >= 262144:
                sizes_by_rows[rows].add(size)
    marlin_total = 0
    for ci, rows, ev in passes:
        ps = parts_of(rows, a.part, a.min_part)
        # (gathered rows carry the entry-scatter padding: a multiple of the TP size)
        rs = {x for r in ps for x in (r, -(-r // 4) * 4, -(-r // 8) * 8)}
        marlin = {r * 64 * K: f"{r} x 64 KiB" for r in rs} | {r * 128 * K: f"{r} x 128 KiB" for r in rs}
        hits = collections.Counter(marlin[s] for act, _ad, s, _st, _p in ev if act == "alloc" and s in marlin)
        # A hit sized by a part that runs the BF16 layer by expert can only be the NVFP4 layers' Marlin chain; below
        # the threshold the BF16 layer's own fused Triton scratch has the same sizes.
        by_expert = {k: v for k, v in hits.items() if int(k.split(" x ")[0]) >= a.bf16_min}
        fused = {k: v for k, v in hits.items() if int(k.split(" x ")[0]) < a.bf16_min}
        marlin_total += sum(by_expert.values())
        fused_total = globals().setdefault("FUSED", [0])
        fused_total[0] += sum(fused.values())
        print(f"  pass {ci} rows {rows} (parts {ps}): Marlin-sized blocks {by_expert if by_expert else 0}; "
              f"stock fused BF16 scratch (parts under {a.bf16_min} rows) {fused if fused else 0}")
    full_rows = max(r for _, r, _ in passes)
    # Sizes that two one-part passes of different row counts share (a part of `part` rows would match the full pass's
    # parts by construction, so only passes of one part, other than `part` rows, count).
    one_part = [s for r, s in sizes_by_rows.items() if len(parts_of(r, a.part, a.min_part)) == 1 and r != a.part]
    shared = collections.Counter(x for s in one_part for x in s)
    fixed = sizes_by_rows[full_rows] & {x for x, n in shared.items() if n >= 2}
    print(f"Marlin-sized blocks in all passes: {marlin_total}")
    print(f"stock fused BF16 scratch blocks (parts under the by-expert threshold): {globals().get('FUSED', [0])[0]}")
    for ci, rows, ev in passes:
        if rows != full_rows:
            continue
        block = 8192 / a.scale
        fixed_wrong = fixed - {int(block * c * 2) for c in (4096, 8192)}
        live, tot, fixed_live, best, best_fixed = {}, 0, 0, 0, 0
        for action, addr, size, _st, _pool in ev:
            if action == "alloc":
                live[addr] = size
                tot += size
                fixed_live += size if size in fixed_wrong else 0
                if tot > best:
                    best, best_fixed = tot, fixed_live
            elif action == "free_requested" and addr in live:
                s = live.pop(addr)
                tot -= s
                fixed_live -= s if s in fixed_wrong else 0
        print(f"  full pass {ci} ({rows} rows): live peak {best / G:.3f} GiB recorded; row-independent blocks (not block buffers) live then "
              f"{best_fixed / G:.3f} GiB ({100 * best_fixed / max(best, 1):.0f}%), replayed x{a.scale:g}: {a.scale * best_fixed / G:.3f} GiB "
              f"where the judge would hold {best_fixed / G:.3f} (over-scaled by {(a.scale - 1) * best_fixed / G:.3f} GiB)")
    # The by-expert BF16 path's block buffers are (block routes) x (H, 2 H, H) bf16: row-independent, but the block was
    # scaled with the recording (RIG_SORT_BF16_BLOCK), so x scale is right for them.
    block = 8192 / a.scale
    scaled_ok = {int(block * c * 2) for c in (4096, 8192)}
    print("row-independent sizes (MiB, shared by one-part passes of different rows):",
          [f"{s / M:g}{' (by-expert block buffer: x scale is right)' if s in scaled_ok else ''}" for s in sorted(fixed)][:40])


if __name__ == "__main__":
    main()
