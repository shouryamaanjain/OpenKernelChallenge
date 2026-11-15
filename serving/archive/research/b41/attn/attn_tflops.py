"""Batch 41 job 2: achieved TFLOPS of the FA3 prefill attention calls in an nsys capture of one long prompt.

    python3 -I attn_tflops.py CAPTURE.sqlite --config MODEL/config.json --prompt 74307 --cached 33 [--chunk 16384]
    python3 -I attn_tflops.py CAPTURE.sqlite --config MODEL/config.json --rows 753 --prefix 79247   # one later turn

Takes the FA3 forward kernels (flash::FlashAttnFwdSm90<...>) in time order and cuts them into forwards of
num_hidden_layers calls, checking each call's type (causal = full layer, local = sliding layer) against the
config's layer_types. Row counts per forward come from --rows, or from --prompt / --cached / --chunk (one request
chunked at the chunked-prefill size). FLOPs count the attended (query, key) pairs exactly:
    full:    sum over the forward's rows i of (prefix + i + 1) keys
    sliding: sum of min(prefix + i + 1, window) keys
    FLOPs  = 4 * head_dim * q_heads * pairs      (QK^T and PV, 2 FLOPs per multiply-add)
Calls of other forwards (verify steps, short extends) are listed by tile and ignored.
"""
import argparse
import json
import re
import sqlite3
import sys

import numpy as np

FA3 = "FlashAttnFwdSm90"


def kernels(path):
    db = sqlite3.connect(path)
    names = dict(db.execute("select id, value from StringIds"))
    out = []
    for nid, start, end in db.execute("select demangledName, start, end from CUPTI_ACTIVITY_KIND_KERNEL order by start"):
        name = names[nid]
        if FA3 not in name:
            continue
        # mainloop: <Stages, ClusterShape, TileShape_MNK, kHeadDimV, Element, ElementAccum, Arch, Is_causal, Is_local, ...>
        m = re.search(r"CollectiveMainloopFwdSm90<.*?cute::tuple<cute::C<\(int\)(\d+)>, cute::C<\(int\)(\d+)>, "
                      r"cute::C<\(int\)(\d+)>>, \(int\)\d+, ([\w:]+), float, cutlass::arch::Sm90, \(bool\)(\d), "
                      r"\(bool\)(\d)", name)
        if not m:
            continue
        bm, bn, d, elem, causal, local = m.groups()
        out.append(dict(t=start / 1e6, us=(end - start) / 1e3, tile=f"{bm}x{bn}x{d}", elem=elem,
                        kind="full" if causal == "1" else ("sliding" if local == "1" else "noncausal")))
    return out


def pairs(rows, prefix, window=None):
    keys = prefix + np.arange(1, rows + 1, dtype=np.int64)
    if window is not None:
        keys = np.minimum(keys, window)
    return int(keys.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--config", required=True)
    ap.add_argument("--prompt", type=int)
    ap.add_argument("--cached", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--rows", default=None, help="comma list of rows per forward (overrides --prompt)")
    ap.add_argument("--prefix", type=int, default=None, help="prefix of the first listed forward (with --rows)")
    ap.add_argument("--tile", default="192x160x64", help="tile of the prefill instantiation to analyse")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    cfg = cfg.get("text_config", cfg)
    heads, dim, window = cfg["num_attention_heads"], cfg["head_dim"], cfg["sliding_window"]
    types = ["full" if t == "full_attention" else "sliding" for t in cfg["layer_types"]]
    if args.rows:
        rows = [int(r) for r in args.rows.split(",")]
        prefix0 = args.prefix if args.prefix is not None else args.cached
    else:
        total = args.prompt - args.cached
        rows = [min(args.chunk, total - s) for s in range(0, total, args.chunk)]
        prefix0 = args.cached
    calls = kernels(args.db)
    other = {}
    for c in calls:
        if c["tile"] != args.tile:
            other.setdefault((c["tile"], c["kind"]), []).append(c["us"])
    calls = [c for c in calls if c["tile"] == args.tile]
    n = len(types)
    print(f"# {args.db}: q heads {heads}, head dim {dim}, window {window}, layers {n} ({types.count('full')} full); "
          f"rows per forward {rows}, first prefix {prefix0}; {len(calls)} calls of tile {args.tile}")
    if len(calls) < n * len(rows):
        print(f"only {len(calls)} calls for {len(rows)} forwards x {n} layers", file=sys.stderr)
        sys.exit(1)
    tot = {"full": [0.0, 0.0], "sliding": [0.0, 0.0]}
    prefix = prefix0
    print(" fwd   rows  prefix  layer kind      us   TFLOP   TFLOPS")
    for f, r in enumerate(rows):
        group = calls[f * n:(f + 1) * n]
        assert [c["kind"] for c in group] == types, (f, [c["kind"] for c in group])
        for li, c in enumerate(group):
            p = pairs(r, prefix, window if c["kind"] == "sliding" else None)
            flop = 4 * dim * heads * p
            tot[c["kind"]][0] += flop
            tot[c["kind"]][1] += c["us"]
            if c["kind"] == "full" or li == 0:
                print(f" {f:3d} {r:6d} {prefix:7d}  {li:5d} {c['kind']:8s} {c['us']:8.1f} {flop / 1e12:7.3f} "
                      f"{flop / c['us'] / 1e6:8.1f}")
        prefix += r
    for k, (flop, us) in tot.items():
        if us:
            print(f"all {k:8s}: {flop / 1e12:8.2f} TFLOP in {us / 1e3:8.2f} ms = {flop / us / 1e6:6.1f} TFLOPS")
    for (tile, kind), us in sorted(other.items()):
        print(f"other calls: tile {tile} {kind}: {len(us)} calls, median {sorted(us)[len(us) // 2]:.1f} us")


if __name__ == "__main__":
    main()
