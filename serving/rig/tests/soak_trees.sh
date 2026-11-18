#!/usr/bin/env bash
# The same 4-rank soak on several frozen trees back to back, to compare run speed modes (rig-only).
#   soak_trees.sh TAG TREE [TREE ...]     e.g. soak_trees.sh s5 L2 K2   (trees are serving/snap-<TREE>)
# Prints per tree: ready time, load wall time, prefill- and verify-graph capture times, TTFT.
# Timings of multi-rank runs on the one GPU are not comparable across runs: this script exists to show that.
cd /home/ubuntu/okc-work/serving/rig
TAG=$1; shift
for t in "$@"; do
  CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=8192 MAX_TOTAL_TOKENS=200000 TAG=-$TAG$t \
    FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024" \
    tests/run_verify_attn.sh 4 /work/serving/snap-$t -e128h64 16 3 9000 > logs/vattn-$TAG$t.out 2>&1
  d=logs/vattn-tp4-e128h64-$TAG$t
  echo "$t: $(grep -h 'ready after' logs/vattn-$TAG$t.out) | wall $(grep -ho 'wall=[0-9.]*s' $d/load.out)" \
    "| prefill capture $(grep -h 'Capture target prefill CUDA graph end' $d/server.log | grep TP0 | grep -o 'elapsed=[0-9.]* s')" \
    "| verify capture $(grep -h 'Capture target verify CUDA graph end' $d/server.log | grep TP0 | grep -o 'elapsed=[0-9.]* s')" \
    "| $(grep -h 'all turns: TTFT' logs/vattn-$TAG$t.out) | $(grep -h tracebacks logs/vattn-$TAG$t.out) | $(date -u +%T)"
done
