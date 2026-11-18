#!/usr/bin/env python3
"""Markdown tables from analyze.py --json outputs:  report.py c1.json c4.json > tables.md"""
import json
import sys

from roles import target_layer_roles

TBps = 3.0e12  # memory floor bandwidth (bytes/s) used for the floor column
MB = 1e6
# weight bytes per op role prefix (rank32 shapes, TP1 rig); experts filled per load below
FLOORS = {
    "QKV+o-gate": 8192 * 2304 * 2,
    "o_proj": 1024 * 8192 * 2,
    "pooler": 8192 * 4096 * 2,
    "unpooler": 4096 * 8192 * 2,
    "router logits GEMM": 32 * 8192 * 4,
    "router logits, split-bf16": 32 * 8192 * 2,
}
EXPERT_BYTES = (3 * 4096 * 4096) // 2 + (3 * 4096 * 4096) // 16  # NVFP4 codes + e4m3 block scales per expert


def expected_distinct(tokens, experts=32, topk=8):
    return experts * (1 - (1 - topk / experts) ** tokens)


def layer_table(L, tokens):
    rows = L["rows"]
    roles = target_layer_roles(rows)
    out = ["| # | kernel (demangled, shortened) | stream | grid | med us | p10-p90 | gap | same-stream gap | role / call site |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r, role in zip(rows, roles):
        out.append(f"| {r['pos']} | `{r['name'][-70:]}` | {r['stream']} | {r['grid']} | {r['dur']:.1f} | "
                   f"{r['p10']:.1f}-{r['p90']:.1f} | {r['gap']:.1f} | {r['sgap']:.1f} | {role} |")
    out.append(f"\nSum of median durations {L['sum_dur']:.1f} us; sum of positive gaps {L['sum_gap']:.1f} us; "
               f"median wall incl. leading gap {L['wall']:.1f} us; {len(rows)} launches; {L['n']}/{L['of']} instances "
               f"share this sequence.")
    return "\n".join(out), roles


def floors(L, tokens, roles):
    out = []
    for r, role in zip(L["rows"], roles):
        b = None
        for k, v in FLOORS.items():
            if role.startswith(k):
                b = v
        if "experts" in role:
            d = expected_distinct(tokens)
            b = d * EXPERT_BYTES
            role = role.split(":")[0] + f" (~{d:.1f} distinct experts of 32 if routing is uniform)"
        if b is None:
            continue
        fl = b / TBps * 1e6
        out.append(f"| {r['pos']} | {role[:60]} | {b / MB:.1f} | {fl:.1f} | {r['dur']:.1f} | {r['dur'] / fl:.2f}x |")
    return out


def main():
    loads = [(p, json.load(open(p))) for p in sys.argv[1:]]
    for path, J in loads:
        tokens = 8 if "c1" in path else 32
        print(f"\n### {path}: {J['nsteps']} steady steps, median step period {J['period']:.1f} us, verify tokens {tokens}\n")
        print("| part | launches | kernel us | positive gaps us | GPU idle us |\n|---|---|---|---|---|")
        for k, t in J["totals"].items():
            print(f"| {k} | {t['n']:.0f} | {t['kern']:.1f} | {t['gap']:.1f} | {t['idle']:.1f} |")
        for li in range(5):
            L = J.get(f"layer{li}")
            if not L:
                continue
            kind = "full attention" if li == 1 else "sliding"
            tab, roles = layer_table(L, tokens)
            print(f"\n#### {path} target layer {li} ({kind})\n")
            print(tab)
            ch = L.get("chains") or []
            if ch:
                print("\nChains of consecutive main-stream kernels each < 5 us (wall = kernels + same-stream gaps):\n")
                for c in ch:
                    print(f"- pos {c['start']}-{c['end']}: {c['n']} launches, {c['wall']:.1f} us wall, {c['work']:.1f} us in kernels")
            fl = floors(L, tokens, roles)
            if fl:
                print("\nMemory floor at 3.0 TB/s:\n\n| # | op | bytes MB | floor us | measured us | measured / floor |\n|---|---|---|---|---|---|")
                print("\n".join(fl))


if __name__ == "__main__":
    main()
