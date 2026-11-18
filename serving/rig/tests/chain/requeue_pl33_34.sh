#!/usr/bin/env bash
# Requeue of queues pl33 and pl34 (stopped by hand Nov 17 11:45 UTC to free the card): run them back to back.
cd /home/ubuntu/okc-work/serving/rig
echo "queue pl32 done (requeue marker) $(date -u +%T)" >> logs/chain-pl.status
tests/chain/queue_pl33.sh > logs/queue_pl33.out 2>&1
tests/chain/queue_pl34.sh > logs/queue_pl34.out 2>&1
