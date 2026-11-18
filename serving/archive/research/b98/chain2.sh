#!/usr/bin/env bash
# PL9q11 validation chain, second form: each queue script from its frozen copy in research/b98/queue/ (another builder
# overwrote rig/tests/chain/queue_pl96.sh), each in its own GPU slot (rig/gpu_slot.sh), in the order given.
cd /home/ubuntu/okc-work/serving/rig
for q in "$@"; do
  ./gpu_slot.sh $q bash /home/ubuntu/okc-work/serving/research/b98/queue/queue_$q.sh > logs/slot-$q.out 2>&1
done
