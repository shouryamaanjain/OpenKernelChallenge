#!/usr/bin/env bash
# Queue 99 (Nov 18, builder b104, PL9q12; run inside rig/gpu_slot.sh): F1 timing around the 2,048-row point where pl96
# measured a loss after the GEMM at H 4096 (-8.6 us): research/b41/f1/time_f1.py (inside CUDA graphs, after a cuBLAS
# GEMM) at the per-rank row counts of SP prefill parts (256 .. 8,192), twice with PDL and once with --no-pdl (separate
# builds), on the tree given. Output: rig/logs/pl99-f1-*.out; summary: research/b104/f1_rows_table.py.
#   queue_pl99.sh [TREE]      (default /work/serving/wt-pl9x)
#   queue_pl99.sh test TREE   F1's bit-identity test on TREE (research/b104/test_f1_bitexact_q12.py: test_f1_bitexact.py
#                             with the predicate expected false above the tree's _MAX_ROWS), real checkpoint weights, --module
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
if [[ ${1:-} == test ]]; then
  T=$2; O=logs/pl99-f1test-$(basename $T).out
  docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T/python python /work/serving/research/b104/test_f1_bitexact_q12.py --module --real /work/serving/rig/models/muse-L5-rank32-real" > $O 2>&1
  st "pl99 [b104 F1 test] $T: exit $?: $(grep -m1 '^RESULT' $O | cut -c1-120); $(grep -m1 '^op from' $O | cut -c1-40)"
  exit 0
fi
T=${1:-/work/serving/wt-pl9x}
O=logs/pl99-f1
R=256,384,512,768,1024,1536,2048,3072,4096,8192
for run in 1 2; do
  docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T/python python /work/serving/research/b41/f1/time_f1.py --rows $R" > $O-pdl-$run.out 2>&1
done
docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T/python python /work/serving/research/b41/f1/time_f1.py --rows $R --no-pdl" > $O-nopdl.out 2>&1
python3 /home/ubuntu/okc-work/serving/research/b104/f1_rows_table.py $O-pdl-1.out $O-pdl-2.out $O-nopdl.out > $O-table.txt 2>&1
st "pl99 [b104 PL9q12] F1 after a GEMM by rows (us saved per norm; PDL run 1 / run 2 / no PDL): $(tr '\n' ';' < $O-table.txt | cut -c1-900)"
st "pl99 [b104] done"
