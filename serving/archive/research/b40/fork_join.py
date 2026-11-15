"""Batch 40 job 3: critical path of one target layer in a verify step, from the decode_anatomy_b nsys exports
(patch-K + decode reorder = patch-N's decode device code; TP1 rank-shaped rig model, 5 layers).

Reuses rig/decode_anatomy/analyze.py (load, group_graphs, annotate, split_layers) read-only.
For every steady target-graph replay and every layer it locates:
  fork  = end of the attention boundary (first norm_residual kernel of the layer)
  router branch (main stream): cutlass TF32 GEMM | split-bf16 GEMMs ... -> routing_kernel end
  pooler branch (side stream): pooler GEMM -> reduce -> pre-expert layer norm end
  join  = start of moe_kernel
and prints mean / median of each op's duration plus the critical-path attribution
(which branch ends last before the join, and by how much).

  python3 -I fork_join.py ../../rig/decode_anatomy_b/c1.sqlite
"""
import statistics
import sys

sys.dont_write_bytecode = True  # importing rig/decode_anatomy/analyze.py must not write outside research/
sys.path.insert(0, "/home/ubuntu/okc-work/serving/rig/decode_anatomy")
sys.path.insert(0, "/work/serving/rig/decode_anatomy")

import analyze as A  # noqa: E402


def stats(xs):
    return statistics.mean(xs), statistics.median(xs)


def main(path):
    ops = A.load(path)
    graphs = A.group_graphs(ops)
    tgt = [g for g in graphs if g["attn"] >= 2]
    gid = max(set(g["gid"] for g in tgt), key=lambda x: sum(1 for g in tgt if g["gid"] == x))
    tgt = [g for g in tgt if g["gid"] == gid]
    # skip the first replays (warm-up)
    tgt = tgt[5:]
    per = {}
    span = {"router": [], "pooler": [], "join_wait_after_last": [], "fork_to_moe": [], "layer_wall": [],
            "router_last": [], "main_stream_layer_ops": []}
    names_seen = {}
    for g in tgt:
        tops = A.annotate(g["ops"])
        _, layers, _ = A.split_layers(tops)
        for li, lay in enumerate(layers):
            if li in (0, len(layers) - 1):
                continue  # use the middle layers (full 15-op sequence, no prologue / epilogue effects)
            bnd = [o for o in lay if "norm_residual" in o["n"]]
            moe = [o for o in lay if "moe_kernel" in o["n"]]
            if len(bnd) < 1 or not moe:
                continue
            fork = bnd[0]["e"]
            moe0 = moe[0]
            main_st = moe0["st"]
            between = [o for o in lay if o["s"] >= bnd[0]["e"] - 1 and o["e"] <= moe0["s"] + 1 and o is not bnd[0]]
            router = [o for o in between if o["st"] == main_st]
            side = [o for o in between if o["st"] != main_st]
            if not router or not side:
                continue
            r_end = max(o["e"] for o in router)
            p_end = max(o["e"] for o in side)
            span["router"].append((r_end - fork) / 1e3)
            span["pooler"].append((p_end - fork) / 1e3)
            span["router_last"].append(1.0 if r_end >= p_end else 0.0)
            span["join_wait_after_last"].append((moe0["s"] - max(r_end, p_end)) / 1e3)
            span["fork_to_moe"].append((moe0["s"] - fork) / 1e3)
            span["layer_wall"].append((max(o["e"] for o in lay) - lay[0]["s"]) / 1e3)
            for pos, o in enumerate(lay):
                key = (pos, o["st"] == main_st, A.short(o["n"], 48))
                per.setdefault(key, []).append(o["d"])
                names_seen[key] = o["grid"]
    print(f"# {path}: target graph {gid}, {len(tgt)} replays used, middle layers only")
    print(" pos stream   mean    med  name")
    for key in sorted(per):
        m, md = stats(per[key])
        if len(per[key]) < 0.5 * len(span["router"]):
            continue
        print(f" {key[0]:3d} {'main' if key[1] else 'side':6s} {m:6.2f} {md:6.2f}  {key[2]}")
    print("fork (end of attn boundary) -> ...      mean    med")
    for k in ("router", "pooler", "fork_to_moe", "join_wait_after_last", "layer_wall"):
        m, md = stats(span[k])
        print(f"  {k:36s} {m:6.2f} {md:6.2f}")
    print(f"  router branch ends last in {100 * statistics.mean(span['router_last']):.0f}% of layer instances")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
