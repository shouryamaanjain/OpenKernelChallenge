"""Summarize marlin_cfg_sweep.py JSONL: per (T, skew) default vs best full / gemm1 / gemm2.

    python3 rig/bench/marlin_cfg_report.py rig/logs/marlin-cfg/sweep1.jsonl [more.jsonl ...] [--all]
"""

import json
import sys


def matrix(paths, key):
    """One row per config, one column per (file, T, skew): % change of `key` vs default."""
    cols, table = [], {}
    for path in paths:
        tag = path.rsplit("/", 1)[-1].removesuffix(".jsonl")
        for line in open(path):
            rec = json.loads(line)
            m = rec["meta"]
            d = next(r for r in rec["rows"] if r["spec"] == "default")
            col = f"{tag}:T{m['T']}s{m['skew']}"
            cols.append((col, d[key]))
            for r in rec["rows"]:
                table.setdefault(r["spec"], {})[col] = (
                    "  err" if "error" in r else f"{100 * (r[key] / d[key] - 1):+5.1f}"
                )
    print(f"== {key}: % vs default (default us in header)")
    print(f"{'config':28s} " + " ".join(f"{c.split(':')[1]:>9s}" for c, _ in cols))
    print(f"{'(default us)':28s} " + " ".join(f"{v:9.1f}" for _, v in cols))
    for spec, row in table.items():
        print(f"{spec:28s} " + " ".join(f"{row.get(c, '    -'):>9s}" for c, _ in cols))


def main():
    paths = [p for p in sys.argv[1:] if not p.startswith("--")]
    show_all = "--all" in sys.argv
    if "--matrix" in sys.argv:
        for key in ("full", "gemm1", "gemm2"):
            matrix(paths, key)
        return
    for path in paths:
        print(f"### {path}")
        for line in open(path):
            rec = json.loads(line)
            m, rows = rec["meta"], [r for r in rec["rows"] if "error" not in r]
            d = next(r for r in rows if r["spec"] == "default")
            print(
                f"T={m['T']:3d} skew={m['skew']} routes={m['local_routes']} experts={m['distinct_local_experts']}"
                f" blocks={m['valid_blocks']} bm={m['block_m']} | default full {d['full']:.1f}"
                f" g1 {d['gemm1']:.1f} g2 {d['gemm2']:.1f}"
            )
            for key in ("full", "gemm1", "gemm2"):
                b = min(rows, key=lambda r: r[key])
                print(
                    f"   best {key:5s}: {b['spec']:28s} {b[key]:7.1f} ({100 * (b[key] / d[key] - 1):+5.1f}%)"
                    f"  [full {b['full']:.1f} g1 {b['gemm1']:.1f} g2 {b['gemm2']:.1f}]"
                    f" out_bitwise={b['out_bitwise']} out_maxdiff={b['out_maxdiff']:.3g}"
                    f" g1_ndiff={b['g1_ndiff']} g2_ndiff={b['g2_ndiff']} finite={b['finite']}"
                )
            if show_all:
                for r in sorted(rows, key=lambda r: r["full"]):
                    print(
                        f"      {r['spec']:28s} full {r['full']:7.1f} ({100 * (r['full'] / d['full'] - 1):+5.1f}%)"
                        f" g1 {r['gemm1']:7.1f} ({100 * (r['gemm1'] / d['gemm1'] - 1):+5.1f}%)"
                        f" g2 {r['gemm2']:7.1f} ({100 * (r['gemm2'] / d['gemm2'] - 1):+5.1f}%)"
                    )
            errs = [r for r in rec["rows"] if "error" in r]
            if errs and show_all:
                print("      errors: " + ", ".join(r["spec"] for r in errs))


if __name__ == "__main__":
    main()
