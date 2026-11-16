#!/usr/bin/env python3
"""Batch 80 audit of a rig run (reads files only): research/b76/audit_run.py's checks plus the CE5 items.

    python3 research/b80/audit_run80.py RUN_DIR [--log server-b.log] [--out STEP.out] [--ranks 4] [--min-tokens 4096]

Adds to b76's report:
  pulled-gather counter (rig shim RIG_LOG_PULL logs "rig: pulled qkv gathers N (shard rows R)" at N = 1, 10, 100, ...),
  the load-time "(least of K ranks)" lines and the late rank-0 repeat, SP-sized prefill batches (new tokens >= min
  tokens; each runs every layer's qkv through g once), the allocator OOM warnings (DFlash sampling pre-warm's graph-pool
  borrow on the rig: 8 per server in every rig run since X13, a known artifact), and the "SP g" / "TP all-reduce" lines.
"""
import argparse
import json
import os
import re
import subprocess
import sys

B76 = "/home/ubuntu/okc-work/serving/research/b76/audit_run.py"


def extra(path, min_tokens, ranks=4):
    out = {"_ranks": ranks}
    try:
        lines = open(path, errors="replace", newline="").read().split("\n")  # newline="": line numbers as grep -n (tqdm \r stays inside a line)
    except OSError:
        return {"missing": path}
    pulls = [re.search(r"rig: pulled qkv gathers (\d+) \(shard rows (\d+)\)", ln) for ln in lines]
    pulls = [(int(m.group(1)), int(m.group(2))) for m in pulls if m]
    out["pulled_gathers_logged_max"] = max((p[0] for p in pulls), default=0)
    out["pulled_gather_shard_rows_seen"] = sorted({p[1] for p in pulls})
    least = [i for i, ln in enumerate(lines) if "(least of " in ln]
    out["least_of_lines"] = len(least)
    ready = next((i for i, ln in enumerate(lines) if "Application startup complete" in ln), None)
    first_req = next((i for i, ln in enumerate(lines) if ready is not None and i > ready and "Prefill batch" in ln), None)
    if least and first_req is not None:
        out["bytes_last_least_to_first_request"] = sum(len(x) + 1 for x in lines[least[-1] + 1:first_req])
    toks = [int(m.group(1)) for m in (re.search(r"Prefill batch.*#new-token: (\d+)", ln) for ln in lines) if m]
    out["prefill_batches"] = len(toks)
    out["sp_sized_prefill_batches"] = sum(t >= min_tokens for t in toks)
    out["allocator_oom_warnings"] = sum("memory allocation failed with OOM" in ln for ln in lines)
    out["sp_g_lines"] = [re.sub(r"^.*?\] ", "", ln)[:170] for ln in lines if "SP g of" in ln][-2:]
    out["tp_allreduce_lines"] = [re.sub(r"^.*?\] ", "", ln)[:120] for ln in lines if "TP all-reduce of" in ln][-1:]
    out["ready_line"] = ready
    # Multimem gatherer fallback per rank: all ranks in the same build = symmetric (safe); fewer than all = the
    # rank-asymmetric fallback that deadlocks (a rank in NCCL, the others in symm_mem.rendezvous).
    mm = {}
    for ln in lines:
        m = re.search(r"TP(\d+)[^\]]*\] multimem all-gather disabled \(([^)\n]{0,60})", ln)
        if m:
            mm.setdefault(int(m.group(1)), []).append(m.group(2).strip())
    out["multimem_disabled_per_rank"] = {r: len(v) for r, v in sorted(mm.items())}
    counts = set(out["multimem_disabled_per_rank"].values())
    if mm and (len(mm) < out.get("_ranks", 4) or len(counts) > 1):
        out["MULTIMEM_ASYMMETRIC"] = {r: v[0] for r, v in sorted(mm.items())}
    out["watchdog_timeouts"] = sum("watchdog timeout" in ln for ln in lines)
    out["cuda_oom_errors"] = sum("OutOfMemoryError" in ln for ln in lines)
    out.pop("_ranks")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--log", default="server.log")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--min-tokens", type=int, default=4096)
    a = ap.parse_args()
    cmd = [sys.executable, B76, a.run_dir, "--log", a.log, "--ranks", str(a.ranks)] + (["--out", a.out] if a.out else [])
    print(subprocess.run(cmd, capture_output=True, text=True).stdout.rstrip())
    for k, v in extra(os.path.join(a.run_dir, a.log), a.min_tokens, a.ranks).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
