#!/usr/bin/env bash
# Queue 96 (Nov 18, builder b104, PL9q12 step 2): F1 (the bit-identical JIT RMSNorm) on the PL9q12 tree, one
# process: research/b41/f1/test_f1_bitexact.py with the real checkpoint's norm weights and the tree's norm modules
# (--module), then time_f1.py (inside CUDA graphs, after a GEMM) at 1 / 8 / 32 / 256 rows, plus 2,048 / 16,384
# (prefill sizes: the op runs at every row count). Run it through rig/gpu_slot.sh.
#   queue_pl96.sh [TREE]      (default /work/serving/wt-pl9x)
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
T=${1:-/work/serving/wt-pl9x}
O=logs/pl96-f1
docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T/python python /work/serving/research/b41/f1/test_f1_bitexact.py --module --real /work/serving/rig/models/muse-L5-rank32-real" > $O-bitexact.out 2>&1
rc1=$?
docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T/python python /work/serving/research/b41/f1/time_f1.py --rows 1,8,32,256,2048,16384" > $O-time.out 2>&1
rc2=$?
st "pl96 F1 on $T: bit-identity exit $rc1: $(grep -m1 '^RESULT' $O-bitexact.out | cut -c1-120); op from $(grep -m1 '^op from' $O-bitexact.out | cut -c10-40); timing exit $rc2, $(grep -c '^ *[48][01][90][62] ' $O-time.out) rows of (H, weight, rows) in $O-time.out"
st "queue pl96 done"
