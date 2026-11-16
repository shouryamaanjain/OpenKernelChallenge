"""Audit one rig shape / chain run's logs (reads files only).

    python3 research/b76/audit_run.py rig/logs/shape-snap-X13-rep4 [--out rig/logs/shape-X13.out] [--ranks 4]

Reports: server.log errors / warnings by distinct message, refusals, retractions / aborts, host-tier lines, replica
fills (per rank, hash consistency across ranks), o_proj exchange and lending log lines, per-turn cached / completion
counts from load-c*.out, memory at ready (from the .out), and cache files that appeared after ready (COLD runs).
"""

import argparse
import collections
import glob
import os
import re

WARN_RE = re.compile(r"(Traceback|NCCL WARN|CUDA error|Exception|\bERROR\b|\[E\d|fall(ing)? ?back|fallback|"
                     r"OutOfMemory|out of memory|retract|aborted|needs 32 routed experts|WARNING|Warning|warn)",
                     re.IGNORECASE)
NOISE = (
    "UserWarning: 'python -m sglang.launch_server'",
    "warnings.warn(",
)


def norm(line):
    line = re.sub(r"^\[[^\]]*\]\s*", "", line.strip())
    line = re.sub(r"0x[0-9a-f]+|\b\d+(\.\d+)?\b", "#", line)
    return line[:170]


def server_log(path, ranks):
    out = {}
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError:
        return {"missing": path}
    msgs = collections.Counter()
    for ln in lines:
        if WARN_RE.search(ln) and not any(n in ln for n in NOISE) and "rig: " not in ln:
            msgs[norm(ln)] += 1
    out["lines"] = len(lines)
    tb_idx = [i for i, ln in enumerate(lines) if "Traceback" in ln]
    shutdown = 0
    for i in tb_idx:
        block = "\n".join(lines[i:i + 25])
        if ("CancelledError" in block or "KeyboardInterrupt" in block or "SystemExit" in block) and (
                "uvicorn" in block or "asyncio" in block or "runners.py" in block):
            shutdown += 1
    out["tracebacks"] = len(tb_idx)
    out["tracebacks_not_shutdown"] = len(tb_idx) - shutdown
    if len(tb_idx) - shutdown:
        out["first_non_shutdown_traceback"] = [ln[:200] for ln in lines[tb_idx[0]:tb_idx[0] + 12]]
    out["messages"] = msgs.most_common(40)
    out["refusal"] = sum("needs 32 routed experts" in ln for ln in lines)
    out["retract"] = sum("Retract requests" in ln or "retract_decode" in ln for ln in lines)
    out["aborted"] = sum("aborted" in ln.lower() for ln in lines)
    out["hicache_lines"] = sum(bool(re.search("hicache|hierarchical", ln, re.I)) for ln in lines)
    fills = [re.search(r"rig: replicas filled: rank (\d+) entries (\d+) hash ([0-9a-f]+) rows here (\d+)", ln)
             for ln in lines]
    fills = [m.groups() for m in fills if m]
    per_rank = collections.Counter(f[0] for f in fills)
    by_hash = collections.Counter(f[2] for f in fills)
    out["fills"] = len(fills)
    out["fills_per_rank"] = dict(sorted(per_rank.items()))
    out["hashes"] = len(by_hash)
    out["hashes_not_on_all_ranks"] = sum(1 for h, c in by_hash.items() if c != ranks)
    rows_by_rank = collections.Counter()
    for r, _, _, rows in fills:
        rows_by_rank[r] += int(rows)
    out["replica_rows_filled_per_rank"] = dict(sorted(rows_by_rank.items()))
    op = [int(m.group(1)) for m in (re.search(r"rig: replicated o_proj exchanges (\d+)", ln) for ln in lines) if m]
    out["oproj_max"] = max(op) if op else 0
    lend = [ln for ln in lines if "rig: expert lending" in ln]
    out["lending_last"] = re.sub(r"^.*rig: ", "", lend[-1]) if lend else None
    # Prefill batch lines: cached tokens per batch, and the largest full / swa usage seen.
    usage = [re.search(r"full token usage: ([0-9.]+), swa token usage: ([0-9.]+)", ln) for ln in lines]
    usage = [(float(m.group(1)), float(m.group(2))) for m in usage if m]
    out["max_full_usage"] = max((u[0] for u in usage), default=None)
    out["max_swa_usage"] = max((u[1] for u in usage), default=None)
    m = [re.search(r"max_total_num_tokens=(\d+)", ln) for ln in lines]
    m = [x.group(1) for x in m if x]
    out["max_total_num_tokens"] = m[0] if m else None
    return out


def load_turns(path):
    rows = []
    for ln in open(path, errors="replace"):
        m = re.search(r"conv=\s*(\d+) turn=(\d+) prompt=(\d+) cached=(\d+) completion=(\d+)", ln)
        if m:
            rows.append(tuple(int(x) for x in m.groups()))
    convs = collections.defaultdict(list)
    for c, t, p, ca, co in rows:
        convs[c].append((t, p, ca, co))
    short = sum(1 for r in rows if r[4] != 220)
    lost = []
    for c, turns in convs.items():
        turns.sort()
        for (t0, p0, _, co0), (t1, p1, ca1, _) in zip(turns, turns[1:]):
            expect = p0 + co0  # the previous turn's prompt and reply are this turn's prefix
            if ca1 < 0.9 * expect:
                lost.append((c, t1, ca1, expect))
    return {"requests": len(rows), "short_completions": short, "lost_prefixes": lost,
            "turn0_cached": sorted(r[3] for r in rows if r[1] == 0)}


def cold(run_dir):
    files = {os.path.basename(p)[6:-4]: set(open(p).read().split()) for p in glob.glob(f"{run_dir}/cache-*.txt")}
    if "ready" not in files:
        return None
    out = {}
    prev = files["ready"]
    for rung in sorted(k for k in files if k != "ready"):
        new = sorted(files[rung] - prev)
        out[rung] = new
        prev = files[rung] | prev
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--log", default="server.log")
    a = ap.parse_args()
    print(f"== {a.run_dir}")
    if a.out and os.path.exists(a.out):
        for ln in open(a.out):
            if ln.startswith(("ready after", "GPU MiB", "rung ", "  new cache", "lending log", "tracebacks", "server error",
                              "launch failed")):
                print("  out: " + ln.rstrip()[:240])
    s = server_log(os.path.join(a.run_dir, a.log), a.ranks)
    for k, v in s.items():
        if k == "messages":
            print("  distinct warning / error messages (count, text):")
            for msg, c in v:
                print(f"    {c:5d}  {msg}")
        else:
            print(f"  {k}: {v}")
    for p in sorted(glob.glob(f"{a.run_dir}/load-c*.out")):
        t = load_turns(p)
        lost = t["lost_prefixes"]
        print(f"  {os.path.basename(p)}: requests {t['requests']}, completions != 220: {t['short_completions']}, "
              f"later turns with cached < 90% of the previous prompt + reply: {len(lost)} {lost[:6]}")
    c = cold(a.run_dir)
    if c is not None:
        for rung, new in c.items():
            kinds = collections.Counter()
            for f in new:
                parts = f.lstrip("./").split("/")
                if "triton" in parts:
                    name = re.sub(r"^__grp__", "", parts[-1]).rsplit(".", 1)[0]
                    kinds[("triton", name)] += 1
                elif "jit" in parts:
                    kinds[("jit", parts[parts.index("jit") + 2] if len(parts) > parts.index("jit") + 2 else parts[-1])] += 1
                else:
                    kinds[("other", "/".join(parts[:3]))] += 1
            print(f"  cache files new during {rung}: {len(new)} files, {len(kinds)} artifacts:")
            for (kind, name), n in sorted(kinds.items()):
                print(f"    {kind:6s} {name} ({n} files)")


if __name__ == "__main__":
    main()
