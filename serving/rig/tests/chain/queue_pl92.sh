#!/usr/bin/env bash
# Queue 92 (PL9q11 step 2b; one process, run inside rig/gpu_slot.sh): the TREE's own MuseSpark1xMoE._sorted_bf16_experts
# (imported from snap-PL9q11a) against its MuseSpark1xBf16Experts forward (stock's fused Triton
# experts), judge shapes, rows 4,096-8,192 (multiples of 8), uniform routing (3 seeds) and recorded routing of layers 0
# and 61 for EVERY rank of 8, inputs x/20 and N(0, 1): exact count of unequal elements, max ulp; time and peak for the
# uniform seed-0 and busiest-rank cases (research/b98/bf16_tree_exact.py).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
docker exec -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work/serving/rig/shim:/work/serving/snap-PL9q11a/python -e RIG_STOCK_EXT_DIR=/sgl-workspace/sglang/python \
  okc-serve python3 /work/serving/research/b98/bf16_tree_exact.py > logs/bf16-q11-tree-exact.out 2>&1
O=logs/bf16-q11-tree-exact.out
st "pl92 tree's by-expert path vs fused (one process, judge shapes, rows 4,096-8,192): $(grep -m1 'tree module' $O | cut -c1-140); $(grep SUMMARY $O); comparisons with unequal elements by rows: $(grep '^rows' $O | grep -v 'unequal 0 of' | awk '{print $2}' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}'); largest max ulp $(grep -o 'max ulp [0-9.]*' $O | awk '{print $3}' | sort -g | tail -1); timed: $(grep 'by expert .* ms' $O | sed 's/local routes.*| fused/fused/' | cut -c1-200 | tr '\n' ';' | cut -c1-2400); errors: $(grep -c 'Error\|Traceback' $O)"
st "queue pl92 done"
