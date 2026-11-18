#!/usr/bin/env bash
# PL9q11 validation chain: each queue script in its own GPU slot (rig/gpu_slot.sh), in this order.
cd /home/ubuntu/okc-work/serving/rig
for q in "$@"; do
  ./gpu_slot.sh $q bash tests/chain/queue_$q.sh > logs/slot-$q.out 2>&1
done
