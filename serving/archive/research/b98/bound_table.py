#!/usr/bin/env python3
"""Tables for the pass bound (_PASS_BYTES_PER_ROW) from pl97 / pl98's replay lines.
    bound_table.py research/b98/replays-D.txt 49152 [research/b98/replays-2p.txt 32768] [--scale 4]
Per tree and policy: peak reserved above the first pass's start and trims (fresh 32 users, ladder x3), and the headroom
of the policy's budget over every recorded pass's live peak at the judge's rows (half-scale recordings: rows x2,
bytes x2): budget = pass_rows x KiB a row; headroom = budget / live peak (want >= ~1.15 for every pass shape)."""
import collections
import re
import sys

G = 2.0**30


def main():
    args = sys.argv[1:]
    scale = 2.0
    if "--scale" in args:
        i = args.index("--scale")
        scale = float(args[i + 1])
        del args[i : i + 2]
    for path, pass_rows in zip(args[::2], args[1::2]):
        pass_rows = int(pass_rows)
        text = open(path).read()
        live = collections.defaultdict(list)  # tag -> [(rank, rows, GiB, KB/row)]
        for m in re.finditer(r"^(\S+) rank (\d) live peak per pass: (.*)$", text, re.M):
            for p in re.finditer(r"rows\s+(\d+)\s+\+([\d.]+) GiB \((\d+) KB per row\)", m[3]):
                live[m[1]].append((int(m[2]), int(p[1]), float(p[2]), int(p[3])))
        rows = collections.defaultdict(dict)
        for m in re.finditer(r"^(\S+) soft:([\d.]+) users (\S+) x(\d) seed (\d) rank (\d): \+([\d.-]+) at end, peak reserved \+([\d.]+); trims (\d+)", text, re.M):
            tag, g, users, seed, rank = m[1], float(m[2]), m[3], int(m[5]), int(m[6])
            kind = "fresh32" if users == "32" else "ladder"
            rows[(tag, g)][(kind, seed, rank)] = (float(m[8]), int(m[9]))
        print(f"== {path} (judge pass rows {pass_rows})")
        for tag in sorted(live):
            worst = sorted(live[tag], key=lambda x: -x[3])[:4]
            print(f"  {tag} live peaks (rank, recorded rows, GiB, KB a row), highest per row first: {worst}")
        for (tag, g), runs in sorted(rows.items()):
            kib = g * G / pass_rows / 1024
            budget = g  # GiB at the judge's rows
            heads = [budget / (scale * gib) for (_r, _rows, gib, _kb) in live.get(tag, [])]
            fr = [v for (k, _s, _r), v in runs.items() if k == "fresh32"]
            la = [v for (k, _s, _r), v in runs.items() if k == "ladder"]
            fmt = lambda vs: (f"peak +{min(p for p, _ in vs):.2f}..+{max(p for p, _ in vs):.2f} GiB, trims {min(t for _, t in vs)}..{max(t for _, t in vs)} (n={len(vs)})" if vs else "-")
            print(f"  {tag} soft:{g:<5} ({kib:5.0f} KiB a row): fresh 32 users {fmt(fr)} | ladder x3 {fmt(la)} | "
                  f"budget / live peak at judge rows: min {min(heads) if heads else float('nan'):.2f}")


if __name__ == "__main__":
    main()
