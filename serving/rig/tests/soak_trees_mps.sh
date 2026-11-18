#!/usr/bin/env bash
# The 4-rank soak of soak_trees.sh with the ranks as MPS clients (kernels of the four ranks run concurrently instead
# of being time-sliced), to see whether run speed differences between trees are a time-slicing artifact (rig-only).
#   soak_trees_mps.sh TAG TREE [TREE ...]     (trees are serving/snap-<TREE>); waits for a running soak_trees.sh
cd /home/ubuntu/okc-work/serving/rig
TAG=$1; shift
while pgrep -x soak_trees.sh > /dev/null; do sleep 5; done
./mps.sh start
for t in "$@"; do
  RIG_MPS=1 CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=8192 MAX_TOTAL_TOKENS=200000 TAG=-$TAG$t \
    FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024" \
    tests/run_verify_attn.sh 4 /work/serving/snap-$t -e128h64 16 3 9000 > logs/vattn-$TAG$t.out 2>&1
  d=logs/vattn-tp4-e128h64-$TAG$t
  echo "$t (MPS): $(grep -h 'ready after' logs/vattn-$TAG$t.out) | wall $(grep -ho 'wall=[0-9.]*s' $d/load.out)" \
    "| prefill capture $(grep -h 'Capture target prefill CUDA graph end' $d/server.log | grep TP0 | grep -o 'elapsed=[0-9.]* s')" \
    "| verify capture $(grep -h 'Capture target verify CUDA graph end' $d/server.log | grep TP0 | grep -o 'elapsed=[0-9.]* s')" \
    "| $(grep -h 'all turns: TTFT' logs/vattn-$TAG$t.out) | $(grep -h tracebacks logs/vattn-$TAG$t.out) | $(date -u +%T)"
done
./mps.sh stop
