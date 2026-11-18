#!/usr/bin/env bash
# Batch 56 job 1: host KV tier A/B on the 20-layer one-rank rig (one TP8 rank's shapes, model -rank32), judge-like
# flags, KV pool capped at the judge's margin. Rig-only; written by the research agent, NOT run by it.
#   hicache_ab.sh TREE [CONFIGS]      e.g. hicache_ab.sh /work/serving/snap-U1 "on off lf"
# Configs:
#   on   the judge's tier: --enable-hierarchical-cache, write_through, page_first (default) host layout
#   off  no host tier (NO_HICACHE=1 in launch.sh = what a `--no enable-hierarchical-cache` line gives)
#   lf   the tier with --hicache-mem-layout layer_first (one zero-copy kernel per pool per write, no staged loop)
#   wb   the tier with --hicache-write-policy write_back (copies only at eviction, which then blocks)
#   p90  off with the KV pool at 0.90 x the working set (forced misses: what a lost prefix costs without the tier)
# Per config: (1) warm first-turn TTFT of fresh 74,160-id prompts and later-turn TTFTs with server stamps
# (bench/later_turn_anatomy.py, 1 user); (2) 32 conversations x 6 turns, 74,160-id first turns
# (agentic_load.py); (3) prefill-batch totals of new and cached tokens from the server log.
# Outputs: rig/logs/hicache-ab/<config>.{server.log,anatomy.out,load.txt,json} and a summary table at the end.
set -uo pipefail
TREE=${1:-/work/serving/snap-U1}; CONFIGS=${2:-"on off lf"}
RIG=/home/ubuntu/okc-work/serving/rig
OUT=$RIG/logs/hicache-ab; mkdir -p $OUT; cd $RIG
# CONVS x (74,160 + 5 x (753 + 220) + 220) tokens of working set; the judge's U at 0.78 holds ~3.0M for 2.75M
# (x1.09), so the pool is capped at 1.09 x that. On the H100 the 20-layer rank holds 1.22M tokens (the draft's bf16
# KV takes 23 GB of it), so 12 conversations is the most that fits without evictions; the host pool is 8 GB
# because the draft's host sidecar is 11 x the target's (40 GB asked for 441 GB of host memory).
CONVS=${CONVS:-12}
WS=$(( CONVS * 79245 ))
CAP=$(( WS * 109 / 100 ))
FLAGS="--swa-full-tokens-ratio 0.15 --min-free-slots-delay 12 --enable-metrics --enable-request-time-stats-logging"
for c in $CONFIGS; do
  ./ctl.sh stop > /dev/null 2>&1
  envs=(MODEL_SUFFIX=-rank32 CHUNKED_PREFILL=16384 PREFILL_GRAPH_MAX=2048 HICACHE_GB=${HICACHE_AB_GB:-8} MAX_TOTAL_TOKENS=$CAP
        LOG=/work/serving/rig/logs/hicache-ab/$c.server.log)
  extra=""
  case $c in
    on) ;;
    off) envs+=(NO_HICACHE=1) ;;
    lf) extra="--hicache-mem-layout layer_first" ;;
    wb) extra="--hicache-write-policy write_back" ;;
    p90) envs+=(NO_HICACHE=1 MAX_TOTAL_TOKENS=$(( WS * 90 / 100 ))) ;;
    *) echo "unknown config $c"; continue ;;
  esac
  env "${envs[@]}" nohup ./launch.sh 1 20 $TREE $FLAGS $extra > /dev/null 2>&1 &
  sleep 40
  ./ctl.sh wait 30000 2400 || { echo "$c: launch failed"; tail -5 $OUT/$c.server.log | cut -c1-300; continue; }
  # 1 user: three fresh 74K conversations of 3 turns (the first one may pay first-use costs: read turns of the 2nd/3rd)
  docker exec okc-serve python3 /work/serving/rig/bench/later_turn_anatomy.py --contexts 74160,74160,74160 --turns 3 \
    > $OUT/$c.anatomy.out 2>&1
  # 32 users, judge-like turn shape
  docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations $CONVS --turns 6 --first-tokens 74160 \
    --first-messages 9 --turn-tokens 753 --max-tokens 120-320 --seed 3 --json /work/serving/rig/logs/hicache-ab/$c.json \
    > $OUT/$c.load.txt 2>&1
  echo "$c: tracebacks $(grep -c Traceback $OUT/$c.server.log)"
done
./ctl.sh stop > /dev/null 2>&1
python3 - "$OUT" $CONFIGS <<'PY'
import json, re, statistics, sys
out, configs = sys.argv[1], sys.argv[2:]
print(f"{'config':6s} {'74K TTFT 2nd/3rd (ms)':>22s} {'later TTFT mean (ms)':>21s} {'32-user wall (s)':>17s} "
      f"{'out tok/s':>10s} {'new tok':>11s} {'cached tok':>11s} {'failed':>7s}")
for c in configs:
    try:
        an = open(f"{out}/{c}.anatomy.out").read()
        load = open(f"{out}/{c}.load.txt").read()
        log = open(f"{out}/{c}.server.log").read()
    except OSError:
        print(f"{c:6s} missing outputs")
        continue
    first = [float(m.group(1)) for m in re.finditer(r"turn 0: .*?TTFT\s+([\d.]+) ms", an)]
    later = [float(m.group(1)) for m in re.finditer(r"turn [1-9]: .*?TTFT\s+([\d.]+) ms", an)]
    wall = re.search(r"wall=([\d.]+)s", load)
    thr = re.search(r"output throughput=([\d.]+)", load)
    failed = re.search(r"failed=(\d+)", load)
    new = sum(int(x) for x in re.findall(r"Prefill batch.*?#new-token: (\d+)", log))
    cached = sum(int(x) for x in re.findall(r"Prefill batch.*?#cached-token: (\d+)", log))
    print(f"{c:6s} {'/'.join(f'{x:.0f}' for x in first[1:3]):>22s} {statistics.mean(later) if later else float('nan'):21.1f} "
          f"{float(wall.group(1)) if wall else float('nan'):17.1f} {float(thr.group(1)) if thr else float('nan'):10.1f} "
          f"{new:11d} {cached:11d} {failed.group(1) if failed else '?':>7s}")
PY
echo "HICACHE AB done $(date -u +%T)"
