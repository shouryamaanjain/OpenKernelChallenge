#!/usr/bin/env bash
# Sweep of the lending plan's constants on the H100 (bench/lending_bench.py, 12 windows of 16,384 rows, same seed):
# prints one total line per setting. Runs under the GPU lock, so it queues behind server tests.
#   lending_plan_sweep.sh TREE
T=${1:-/work/serving/wt-g}
run() { docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T/python timeout 3000 python /work/serving/rig/bench/lending_bench.py --windows 12 $*" 2>&1 | grep "^plan:\|^total" | cut -c1-200; }
run
run --charge 1024
run --charge 1400
run --charge 2048
run --charge 1400 --max-loans 6
run --charge 1400 --max-loans 6 --min-moved 256
run --charge 1024 --max-loans 6 --min-moved 256
echo "SWEEP done $(date -u +%T)"
